"""The panel offscreen, against a local stand-in for the W&B site."""
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest
from PyQt6.QtCore import QCoreApplication, QEvent, QStandardPaths, Qt
from PyQt6.QtWidgets import QApplication


@pytest.fixture(scope="module")
def qapp():
    QStandardPaths.setTestModeEnabled(True)  # never the user's own W&B session
    QApplication.setAttribute(Qt.ApplicationAttribute.AA_ShareOpenGLContexts, True)
    return QApplication.instance() or QApplication(["test"])


@pytest.fixture
def site(monkeypatch):
    requests = []

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            requests.append((self.path, self.headers.get("Cookie")))
            self.send_response(200)
            self.send_header("Content-Type", "text/html")
            self.send_header("Set-Cookie", "session=me; Path=/")
            self.end_headers()
            self.wfile.write(f"<title>{self.path}</title>".encode())

        def log_message(self, *_):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    monkeypatch.setenv("WANDB_BASE_URL", f"http://127.0.0.1:{server.server_port}")
    yield requests
    server.shutdown()


def wait(condition, seconds=20):
    end = time.monotonic() + seconds
    while not condition() and time.monotonic() < end:
        QApplication.processEvents()
        time.sleep(0.01)
    assert condition()


def test_home_is_the_site_of_the_server_wandb_uses(monkeypatch):
    from theta_wandb.panel import home_url
    monkeypatch.delenv("WANDB_BASE_URL", raising=False)
    assert home_url() == "https://wandb.ai/home"
    monkeypatch.setenv("WANDB_BASE_URL", "https://wandb.example.org/")
    assert home_url() == "https://wandb.example.org/home"


def test_the_panel_is_the_site_loaded_when_first_shown(qapp, site):
    from theta_wandb.panel import WandbPanel, WebView
    for _ in range(2):  # the second time as after disabling and enabling the plugin
        site.clear()
        panel = WandbPanel()
        QApplication.processEvents()
        assert panel.view is None and not site
        panel.show()
        wait(lambda: panel.view.title() == "/home")
        assert panel.layout().count() == 1 and panel.layout().itemAt(0).widget() is panel.view
        panel.hide()
        panel.show()
        assert [path for path, _ in site].count("/home") == 1

        panel.view.page().runJavaScript("window.open('/login')")
        wait(lambda: any(w.title() == "/login" for w in panel.view.findChildren(WebView)))
        assert next(cookie for path, cookie in site if path == "/login") == "session=me"
        panel.close_site()
        panel.deleteLater()
        QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
