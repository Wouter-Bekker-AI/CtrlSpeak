"""Exercise real pointer input only on disposable GitHub Windows runners."""
from __future__ import annotations

import ctypes
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def verify(root):
    from PySide6.QtWidgets import QApplication, QTabWidget, QPushButton
    from PySide6.QtTest import QTest
    from utils import screen_windows as win, command_desktop as desktop
    from utils.screen_targets import interpret

    app = QApplication.instance() or QApplication(["screen-fixture"])

    def run(fn, *args):
        with ThreadPoolExecutor(1) as pool:
            task = pool.submit(fn, *args)
            while not task.done():
                app.processEvents()
                time.sleep(.01)
            return task.result()

    def point(phrase):
        target = desktop.foreground()
        assert target and target.hwnd == int(tabs.winId()), target
        rows = run(win.locate, target, interpret(phrase), lambda: True)
        assert len(rows) == 1, (phrase, rows)
        result = run(win.dispatch, rows[0], lambda: desktop.foreground() == target, lambda p: None)
        print("Native Windows", phrase, result, flush=True)
        QTest.qWait(200)

    # The GitHub runner can be elevated. Limit its test exception to the
    # disposable process IDs below. Product builds never relax this check.
    from utils.dictation_integration import desktop_target
    from unittest.mock import patch
    pids = {os.getpid()}
    print("Desktop ready", bool(desktop_target()), "ordinary process", win._ordinary_process(os.getpid()))
    permission = patch.object(win, "_ordinary_process", lambda pid: pid in pids)
    permission.start()
    tabs = QTabWidget()
    tabs.resize(680, 370)
    first = QPushButton("Landing")
    second = QPushButton("Violet Observatory")
    counts = []
    second.clicked.connect(lambda: counts.append(1))
    tabs.addTab(first, "Project Timber")
    tabs.addTab(second, "Research notes - YouTube")
    tabs.addTab(QPushButton("Third"), "Property24 - City map")
    tabs.show()
    tabs.activateWindow()
    first.setFocus()
    QTest.qWait(600)
    point("click on the YouTube tab")
    assert tabs.currentIndex() == 1
    point("click the Violet Observatory button")
    assert counts == [1]
    point("go to property 24 tab")
    assert tabs.currentIndex() == 2 and counts == [1]
    from utils.screen_vision import read_text, capture
    box = win.bounds(desktop.foreground())
    try:
        lines = run(read_text, capture(box))
        print("OCR passes", len(lines), "lines", flush=True)
    except Exception as e:
        print("OCR check", type(e).__name__, str(e), flush=True)
    tabs.close()
    QTest.qWait(150)

    # Chrome is given a new profile and two inert local HTML documents, no account.
    browser = Path(os.environ["ProgramFiles"]) / "Google/Chrome/Application/chrome.exe"
    if not browser.exists():
        browser = Path(os.environ["ProgramFiles(x86)"]) / "Microsoft/Edge/Application/msedge.exe"
    pages = []
    for index, title in enumerate(["Property24 - City map", "Research notes - YouTube"]):
        page = root / ("fixture" + str(index) + ".html")
        page.write_text("<title>" + title + "</title><button>Violet Observatory</button>")
        pages.append(page.as_uri())
    proc = subprocess.Popen([str(browser), "--user-data-dir=" + str(root / "profile"),
                             "--no-first-run", "--no-default-browser-check", "--disable-sync",
                             "--disable-background-networking", "--disable-component-update",
                             "--force-renderer-accessibility", "--disable-default-apps", "--start-maximized",
                             "--disable-features=ChromeWhatsNewUI,PrivacySandboxSettings4", *pages])
    pids.add(proc.pid)
    try:
        for _ in range(75):
            QTest.qWait(200)
            active = desktop.foreground()
            if active and active.app in ("Chrome", "Edge"):
                found = run(win.elements, active, True)
                if len(found) == 2:
                    break
        else:
            raise AssertionError("Expected two local browser tabs")
        print("Browser fixture", active.app, [h.name for h in found], flush=True)
        for command in ("Look at my browser window and click on the YouTube tab", "Go to Property 24 tab"):
            active = desktop.foreground()
            choices = run(win.locate, active, interpret(command), lambda: True)
            assert len(choices) == 1, choices
            result = run(win.dispatch, choices[0], lambda: desktop.foreground() == active, lambda p: None)
            print(command, result, flush=True)
            assert result.startswith("Verified")
            QTest.qWait(300)
    finally:
        if proc.poll() is None:
            subprocess.run(["taskkill", "/F", "/T", "/PID", str(proc.pid)], capture_output=True)
            proc.wait(timeout=10)
        permission.stop()


if __name__ == "__main__":
    if sys.platform != "win32" or os.environ.get("GITHUB_ACTIONS") != "true":
        raise SystemExit("Use an isolated Windows CI runner.")
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
        os.environ.update(APPDATA=folder, LOCALAPPDATA=folder)
        verify(Path(folder))
