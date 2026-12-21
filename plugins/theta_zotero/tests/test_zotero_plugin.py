"""The panel and agent tools share the workspace's explicit collection scope."""

import asyncio
import time
from types import SimpleNamespace

import pytest

from theta_zotero.library import CollectionSelection, ZoteroError, ZoteroLibrary


@pytest.fixture
def library(tmp_path, monkeypatch):
    a, b, c, d = "COLLECT1", "COLLECT2", "COLLECT3", "COLLECT4"
    collections = [
        {"key": a, "data": {"name": "RL"}},
        {"key": b, "data": {"name": "Offline", "parentCollection": a}},
        {"key": c, "data": {"name": "Private"}},
        {"key": d, "data": {"name": "Datasets", "parentCollection": b}},
    ]
    shared = {"key": "ABCDEFGH", "data": {
        "itemType": "journalArticle", "title": "Policy Evaluation", "collections": [a, b],
        "creators": [{"firstName": "Ada", "lastName": "Doe"}], "date": "2024",
        "abstractNote": "A saved abstract.", "DOI": "10.1000/123", "tags": [{"tag": "offline"}],
    }, "bibtex": "@article{doe2024}"}
    private = {"key": "PRIVATE1", "data": {
        "itemType": "journalArticle", "title": "Private paper", "collections": [c],
    }}
    dataset = {"key": "DATASET1", "data": {
        "itemType": "dataset", "title": "Benchmark dataset", "collections": [d],
    }}
    attachment = {"key": "ATTACH01", "data": {
        "itemType": "attachment", "title": "PDF", "collections": [a],
    }}
    pdf = {"key": "PAPER001", "data": {
        "parentItem": shared["key"], "itemType": "attachment", "contentType": "application/pdf",
    }}

    def request(path, **params):
        if path == "collections":
            return collections
        if path == "items/ABCDEFGH/children":
            return [attachment, pdf]
        if path == f"collections/{d}/items/top":
            return [dataset]
        assert path in {f"collections/{a}/items/top", f"collections/{b}/items/top"}
        if "include" in params:
            assert params["include"] == "data,bibtex"
        # Deliberately return out-of-scope rows to exercise the membership check.
        return [shared, private, attachment]

    selection = CollectionSelection(tmp_path)
    monkeypatch.setattr(ZoteroLibrary, "_request", staticmethod(request))

    def read(path, accept):
        assert (path, accept) == ("items/PAPER001/file/view/url", "text/plain")
        return (tmp_path / "Paper #1.pdf").as_uri().encode()

    monkeypatch.setattr(ZoteroLibrary, "_read", staticmethod(read))
    return ZoteroLibrary(selection)


def test_reference_lookup_and_search_follow_collection_changes(library):
    assert library.search("", 10) == []
    library.selection.write(("COLLECT1", "COLLECT2", "REMOVED1"))
    found, = library.search("OFFLINE doe", 10)
    assert found["collections"] == ["RL", "RL / Offline"]
    assert found["source_url"] == "https://doi.org/10.1000/123"
    assert library.reference(found["key"])["bibtex"] == "@article{doe2024}"
    assert library.search("Private paper", 10) == []
    with pytest.raises(ZoteroError, match="unavailable"):
        library.reference("PRIVATE1")
    with pytest.raises(ZoteroError, match="unavailable"):
        library.paper_pdf("COLLECT1", "PRIVATE1")

    CollectionSelection(library.selection.path.parent.parent).write(("COLLECT2",))
    assert library.search("", 10)[0]["collections"] == ["RL / Offline"]
    library.selection.write(())
    with pytest.raises(ZoteroError, match="unavailable"):
        library.reference(found["key"])
    with pytest.raises(ZoteroError, match="unavailable"):
        library.paper_pdf("COLLECT2", found["key"])


def test_linked_plugin_picker_persists_and_filters(library, monkeypatch, linked_workspace):
    pytest.importorskip("PyQt6")
    from PyQt6.QtCore import Qt
    from PyQt6.QtGui import QPainter, QPdfWriter
    from PyQt6.QtTest import QTest
    from PyQt6.QtWidgets import QApplication, QDialog, QTreeWidget

    from src.app.api.workspace import WorkspacePaths
    from src.app.core.provider_catalog import get_catalog
    from src.app.core.provider_loader import load_capability
    from theta_zotero.panel import ZoteroPanel, ZoteroPlugin

    app = QApplication.instance() or QApplication([])
    paths = WorkspacePaths(linked_workspace)
    package, capability = get_catalog(paths).resolve("plugin", "zotero")
    assert package.origin != "bundled"  # Theta no longer ships it
    assert load_capability(package, capability, paths=paths).__name__ == ZoteroPlugin.__name__

    context = SimpleNamespace(tree_toolbar_store=lambda: None, show_status_message=lambda message: None)
    panel = ZoteroPanel(context, library)

    def wait_until(check):
        deadline = time.monotonic() + 5
        while not check() and time.monotonic() < deadline:
            QTest.qWait(10)
        assert check()

    panel.resize(1100, 700)
    panel.show()
    wait_until(panel.btn_refresh.isEnabled)

    def choose(dialog):
        tree = dialog.findChild(QTreeWidget)
        assert [tree.topLevelItem(i).text(0) for i in range(tree.topLevelItemCount())] == [
            "Private", "RL",
        ]
        parent = tree.topLevelItem(1)
        child = parent.child(0)
        assert child.text(0) == "Offline"
        child.setCheckState(0, Qt.CheckState.Checked)
        child.child(0).setCheckState(0, Qt.CheckState.Checked)
        assert parent.checkState(0) == Qt.CheckState.Unchecked
        return QDialog.DialogCode.Accepted

    monkeypatch.setattr(QDialog, "exec", choose)
    panel.btn_collections.click()
    wait_until(panel.btn_refresh.isEnabled)
    assert library.selection.read() == ("COLLECT2", "COLLECT4")
    assert panel.tree.topLevelItemCount() == 1
    parent = panel.tree.topLevelItem(0)
    assert parent.text(0) == "RL"
    assert parent.childCount() == 1
    assert parent.isExpanded()
    offline = parent.child(0)
    assert offline.text(0) == "Offline"
    assert offline.isExpanded()
    assert [offline.child(i).text(0) for i in range(offline.childCount())] == [
        "Policy Evaluation", "Datasets",
    ]
    panel.search.setText("benchmark")
    offline = panel.tree.topLevelItem(0).child(0)
    assert offline.childCount() == 1
    datasets = offline.child(0)
    assert datasets.text(0) == "Datasets"
    assert datasets.child(0).text(0) == "Benchmark dataset"
    panel.search.setText("no match")
    assert panel.tree.topLevelItemCount() == 0
    panel.search.setText("offline")
    offline = panel.tree.topLevelItem(0).child(0)
    assert offline.childCount() == 1
    panel.tree.setCurrentItem(offline.child(0))
    wait_until(lambda: "No local PDF" in panel.preview.toPlainText())
    assert "A saved abstract." in panel.preview.toPlainText()

    writer = QPdfWriter(str(library.selection.path.parent.parent / "Paper #1.pdf"))  # where the fake Zotero serves it
    painter = QPainter(writer)
    painter.drawText(100, 100, "Policy Evaluation")
    painter.end()
    del painter, writer
    panel.btn_refresh.click()
    wait_until(lambda: panel.reader.currentWidget() is panel.pdf_view)
    assert panel.document.pageCount() == 1
    assert "Policy Evaluation" in panel.document.getAllText(0).text()
    assert panel.tree.parentWidget().parentWidget().orientation() == Qt.Orientation.Horizontal
    assert panel.btn_copy.isEnabled()
    panel.btn_copy.click()
    wait_until(panel.btn_refresh.isEnabled)
    assert app.clipboard().text() == "@article{doe2024}"
    panel.tree.setCurrentItem(panel.tree.topLevelItem(0))
    assert panel.reader.currentWidget() is panel.preview
    assert panel.document.pageCount() == 0
    panel.cleanup()
    panel.deleteLater()
    app.processEvents()


def test_mcp_tools_read_current_collection_selection(library):
    pytest.importorskip("mcp")
    from mcp.client import Client

    from theta_zotero.mcp_server import create_server

    async def check_tools():
        async with Client(create_server(library)) as client:
            tools = (await client.list_tools()).tools
            assert {tool.name for tool in tools} == {"search_literature", "get_reference"}
            assert all(tool.annotations.read_only_hint for tool in tools)
            library.selection.write(("COLLECT1", "COLLECT2"))
            results = await client.call_tool("search_literature", {"query": "Ada", "limit": 1})
            assert not results.is_error
            assert results.structured_content["result"][0]["key"] == "ABCDEFGH"
            reference = await client.call_tool("get_reference", {"key": "ABCDEFGH"})
            assert reference.structured_content["bibtex"] == "@article{doe2024}"
            library.selection.write(())
            reference = await client.call_tool("get_reference", {"key": "ABCDEFGH"})
            assert reference.is_error

    asyncio.run(check_tools())
