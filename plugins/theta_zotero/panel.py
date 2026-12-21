"""A Zotero collection tree and local paper reader."""

from __future__ import annotations

from functools import partial
import json
import logging
from pathlib import Path

from PyQt6.QtCore import QObject, QPointF, QRunnable, QSignalBlocker, Qt, QThreadPool, QUrl, pyqtSignal
from PyQt6.QtGui import QDesktopServices, QIcon
from PyQt6.QtPdf import QPdfDocument
from PyQt6.QtPdfWidgets import QPdfView
from PyQt6.QtWidgets import (
    QApplication,
    QDialog,
    QDialogButtonBox,
    QLineEdit,
    QPlainTextEdit,
    QSplitter,
    QStackedWidget,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from src.app.api.desktop import (
    DraggableToolButton,
    FileTreeItem,
    FileTreeWidget,
    Plugin,
    label,
    refresh_tool_icons,
    style_tool_button,
    svg_icon,
)
from src.app.api.desktop import copy_entry, timestamp

from .library import CollectionSelection, ZoteroError, ZoteroLibrary

_REFERENCE = Qt.ItemDataRole.UserRole
_COLLECTION = Qt.ItemDataRole.UserRole + 1
_ICON_COLORS = {(QIcon.Mode.Normal, QIcon.State.Off): "muted", (QIcon.Mode.Selected, QIcon.State.Off): "text"}
_LOG = logging.getLogger(__name__)


ICON = str(Path(__file__).with_name("zotero.svg"))

class _Relay(QObject):
    finished = pyqtSignal(object, object, str)


class _Request(QRunnable):
    def __init__(self, work, token, relay):
        super().__init__()
        self.work = work
        self.token = token
        self.relay = relay

    def run(self):
        result, error = None, ""
        try:
            result = self.work()
        except ZoteroError as exc:
            error = str(exc)
        except Exception:
            _LOG.exception("Zotero request failed")
            error = "Could not read Zotero data."
        try:
            self.relay.finished.emit(self.token, result, error)
        except RuntimeError:
            pass  # The tab was closed during the request.


class ZoteroPanel(FileTreeWidget):
    delete_toolbar_group = None
    mode = "zotero"

    def __init__(self, context, library):
        super().__init__()
        self.context = context
        self.library = library
        self.settings_manager = context.tree_toolbar_store()
        self.collections_by_key = {}
        self.references = {}
        self._loaded = False
        self._busy = False
        self._closed = False
        self._paper = None
        self._paper_generation = 0
        self._relay = _Relay(self)
        self._relay.finished.connect(self._finish)
        self._paper_relay = _Relay(self)
        self._paper_relay.finished.connect(self._show_paper)

        self.btn_collections = self._button("filter", "Choose collections", self._choose_collections)
        self.btn_refresh = self._button("reload", "Refresh Zotero", self.refresh)
        self.btn_search = style_tool_button(DraggableToolButton("search"), "search", "Search references")
        self.btn_open = self._button("file", "Open source", self._open_source)
        self.btn_copy = self._button("copy", "Copy BibTeX", self._copy_bibtex)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 4, 8, 4)
        split = QSplitter(Qt.Orientation.Horizontal)
        split.setChildrenCollapsible(False)
        layout.addWidget(split)

        browser = QWidget()
        browser.setMinimumWidth(210)
        browser_layout = QVBoxLayout(browser)
        browser_layout.setContentsMargins(0, 0, 0, 0)
        self._init_tree_toolbar(browser_layout)
        split.addWidget(browser)

        self.search = QLineEdit()
        self.search.setPlaceholderText("Search by title, author, or tag")
        self.search.setClearButtonEnabled(True)
        self.search.textChanged.connect(self._render)
        self.watch_search()
        browser_layout.addWidget(self.search)

        self.status = label("", "muted")
        self.status.setTextFormat(Qt.TextFormat.PlainText)
        self.status.setWordWrap(True)
        self.status.hide()
        browser_layout.addWidget(self.status)

        self.tree = QTreeWidget()
        self.tree.setHeaderHidden(True)
        self.tree.currentItemChanged.connect(self._selection_changed)
        self._connect_file_tree(self.tree)
        browser_layout.addWidget(self.tree, 1)

        self.reader = QStackedWidget()
        self.preview = QPlainTextEdit()
        self.preview.setReadOnly(True)
        self.preview.setAccessibleName("Reference details")
        self.preview.setPlaceholderText("Select a paper to read it here.")
        self.reader.addWidget(self.preview)
        self.document = QPdfDocument(self.reader)
        self.pdf_view = QPdfView(self.reader)
        self.pdf_view.setAccessibleName("Paper PDF")
        self.pdf_view.setDocument(self.document)
        self.pdf_view.setPageMode(QPdfView.PageMode.MultiPage)
        self.pdf_view.setZoomMode(QPdfView.ZoomMode.FitToWidth)
        self.reader.addWidget(self.pdf_view)
        split.addWidget(self.reader)
        split.setSizes([270, 760])
        split.setStretchFactor(1, 1)
        self._update_actions()

    @staticmethod
    def _button(icon, tooltip, action):
        button = style_tool_button(DraggableToolButton(icon), icon, tooltip)
        button.clicked.connect(action)
        return button

    def _toolbar_groups(self):
        return {"row1_left": [self.btn_collections, self.btn_refresh, self.btn_search],
                "row1_right": [self.btn_open, self.btn_copy]}

    def showEvent(self, event):
        super().showEvent(event)
        if not self._loaded:
            self._loaded = True
            self.refresh()

    def cleanup(self):
        self._closed = True
        self.document.close()

    def refresh_icons(self):
        refresh_tool_icons(self)
        self._render()

    def _set_status(self, text):
        self.status.setText(text)
        self.status.setVisible(bool(text))

    def _start(self, work, receive):
        if self._busy or self._closed:
            return
        self._busy = True
        self._set_status("Reading Zotero…")
        self._update_actions()
        QThreadPool.globalInstance().start(_Request(work, receive, self._relay))

    def _finish(self, receive, result, error):
        if self._closed:
            return
        self._busy = False
        self._set_status(error)
        self._update_actions()
        if not error:
            receive(result)

    def refresh(self):
        self._start(self.library.collection_contents, self._show_references)

    def _show_references(self, contents):
        collections, references = contents
        self.collections_by_key = {collection.key: collection for collection in collections}
        self.references = references
        self._render(reload_paper=True)
        if not references:
            self._set_status("Use Choose collections to show saved references.")

    def _choose_collections(self):
        self._start(self.library.collections, self._show_picker)

    def _show_picker(self, collections):
        if not collections:
            self._set_status("Create a collection in Zotero’s My Library to get started.")
            return
        try:
            selected = self.library.selection.read()
        except ZoteroError as exc:
            self._set_status(str(exc))
            selected = ()

        dialog = QDialog(self)
        dialog.setWindowTitle("Choose Zotero Collections")
        dialog.resize(420, 340)
        layout = QVBoxLayout(dialog)
        tree = QTreeWidget()
        tree.setHeaderHidden(True)
        tree.setAccessibleName("Zotero collections to show")
        items = {collection.key: QTreeWidgetItem([collection.name]) for collection in collections}
        for collection in collections:
            item = items[collection.key]
            parent = items.get(collection.parent_key)
            if parent is None:
                tree.addTopLevelItem(item)
            else:
                parent.addChild(item)
            state = Qt.CheckState.Checked if collection.key in selected else Qt.CheckState.Unchecked
            item.setCheckState(0, state)
        tree.expandToDepth(0)
        for key in selected:
            item = items.get(key)
            while item is not None:
                item.setExpanded(True)
                item = item.parent()
        layout.addWidget(tree)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(dialog.accept)
        buttons.rejected.connect(dialog.reject)
        layout.addWidget(buttons)
        if dialog.exec() == QDialog.DialogCode.Accepted:
            keys = tuple(key for key, item in items.items() if item.checkState(0) == Qt.CheckState.Checked)
            try:
                self.library.selection.write(keys)
            except ZoteroError as exc:
                self._set_status(str(exc))
            else:
                self.references = {group: items for group, items in self.references.items() if group.key in keys}
                self._render()
                self.refresh()
        dialog.deleteLater()

    def _render(self, *, reload_paper=False):
        current = self.tree.currentItem()
        current_group = current.data(0, _COLLECTION) if current else None
        selected = self._selected_reference()
        query = self.search.text().strip()
        with QSignalBlocker(self.tree):
            self.tree.clear()
            folder = svg_icon("folder", _ICON_COLORS, size=16)
            file = svg_icon("file", _ICON_COLORS, size=16)
            groups = {}

            def group_for(collection):
                if collection.key not in groups:
                    parent = self.collections_by_key.get(collection.parent_key)
                    container = group_for(parent) if parent is not None else self.tree
                    group = FileTreeItem(container, [collection.name], folder=True)
                    group.setData(0, _COLLECTION, collection.key)
                    group.setIcon(0, folder)
                    group.setToolTip(0, collection.path)
                    groups[collection.key] = group
                return groups[collection.key]

            for collection, references in self.references.items():
                matches = [reference for reference in references if reference.matches(query)]
                if query and not matches:
                    continue
                group = group_for(collection)
                for reference in sorted(matches, key=lambda item: item.title.casefold()):
                    row = FileTreeItem(group, [reference.title], activity=(
                        timestamp(reference.date_added), timestamp(reference.date_modified or reference.date_added)))
                    row.setData(0, _REFERENCE, reference)
                    row.setData(0, _COLLECTION, collection.key)
                    row.setIcon(0, file)
                    row.setToolTip(0, reference.title)
                    if collection.key == current_group and selected is not None and selected.key == reference.key:
                        self.tree.setCurrentItem(row)
            self.tree.expandAll()
            self._sort_file_items(self.tree)
        self._selection_changed(force=reload_paper)
        self._update_delete_action()

    def archive_entries(self, items):
        entries = []
        library = self.library
        for item in items:
            collection = item.data(0, _COLLECTION)
            reference = item.data(0, _REFERENCE)
            if reference is not None:
                references = [reference]
            else:
                references = next((refs for group, refs in self.references.items() if group.key == collection), ())
            entries.extend((ref.title, partial(self._archive_reference, library, collection, ref)) for ref in references)
        return entries

    @staticmethod
    def _archive_reference(library, collection, reference, target):
        target.mkdir()
        metadata = reference.metadata()
        (target / "Reference.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
        if (pdf := library.paper_pdf(collection, reference.key)) is not None:
            _, write = copy_entry(pdf)
            write(target / "Paper.pdf")

    def _selected_reference(self):
        item = self.tree.currentItem()
        return item.data(0, _REFERENCE) if item else None

    def _update_actions(self):
        reference = self._selected_reference()
        self.btn_collections.setEnabled(not self._busy)
        self.btn_refresh.setEnabled(not self._busy)
        self.btn_open.setEnabled(bool(reference and reference.source_url))
        self.btn_copy.setEnabled(not self._busy and reference is not None)

    def _selection_changed(self, *_, force=False):
        self._update_actions()
        item = self.tree.currentItem()
        reference = self._selected_reference()
        paper = (item.data(0, _COLLECTION), reference.key) if reference is not None else None
        if paper == self._paper and not force:
            return
        self._paper = paper
        self._paper_generation += 1
        self.document.close()
        self.reader.setCurrentWidget(self.preview)
        if paper is None:
            self.preview.clear()
            return
        self.preview.setPlainText("Opening paper…")
        QThreadPool.globalInstance().start(_Request(
            lambda: self.library.paper_pdf(*paper), self._paper_generation, self._paper_relay,
        ))

    def _show_paper(self, generation, path, error):
        if self._closed or generation != self._paper_generation:
            return
        if path is not None:
            self.document.load(str(path))
            if self.document.status() == QPdfDocument.Status.Ready:
                self.pdf_view.pageNavigator().jump(0, QPointF())
                self.reader.setCurrentWidget(self.pdf_view)
                return
            self.document.close()
            error = "Zotero’s PDF could not be displayed."
        reference = self._selected_reference()
        citation = " · ".join(filter(None, (", ".join(reference.authors), reference.date, reference.publication)))
        message = error or "No local PDF is available for this paper."
        self.preview.setPlainText("\n\n".join(filter(None, (reference.title, citation, message, reference.abstract))))

    def _open_source(self):
        reference = self._selected_reference()
        if reference and reference.source_url:
            QDesktopServices.openUrl(QUrl(reference.source_url))

    def _copy_bibtex(self):
        reference = self._selected_reference()
        if reference:
            self._start(lambda: self.library.reference(reference.key), self._copy_result)

    def _copy_result(self, reference):
        if reference["bibtex"]:
            QApplication.clipboard().setText(reference["bibtex"])
            self.context.show_status_message("BibTeX copied")
        else:
            self._set_status("Zotero did not return a BibTeX citation for this item.")


class ZoteroPlugin(Plugin):
    def activate(self, context):
        self.context = context
        library = ZoteroLibrary(CollectionSelection(context.get_data_dir()))
        self.panel = ZoteroPanel(context, library)
        context.add_sidebar_tab("zotero", self.panel, "Zotero", icon_name=ICON, short_label="Zotero",
                                knowledge="Your library's collections, papers and citations.")
        context.add_appearance_listener(self.panel.refresh_icons)

    def deactivate(self):
        self.panel.cleanup()
        self.context.remove_appearance_listener(self.panel.refresh_icons)
        self.context.remove_sidebar_tab("zotero")
        self.panel.deleteLater()
