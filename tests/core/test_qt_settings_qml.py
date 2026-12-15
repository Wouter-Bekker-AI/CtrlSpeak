"""The real QML correction editor stays keyboard-reachable on short displays."""
from pathlib import Path
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("QT_QUICK_BACKEND", "software")

import pytest
from PySide6.QtCore import QEvent, QMetaObject, Qt, QUrl, qInstallMessageHandler
from PySide6.QtQml import QQmlApplicationEngine
from PySide6.QtQuick import QQuickItem
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from utils.qt_bridge import AuroraBridge

pytestmark = pytest.mark.core_headless
ROOT = Path(__file__).resolve().parents[2]


def visual_child(item, name):
    if item.objectName() == name:
        return item
    for child in item.childItems():
        found = visual_child(child, name)
        if found is not None:
            return found
    return None


def test_correction_controls_scroll_into_view_with_keyboard_focus():
    app = QApplication.instance() or QApplication(["settings-viewport-test"])
    app.setQuitOnLastWindowClosed(False)
    bridge = AuroraBridge(offline=True, start_timer=False)
    bridge._publish(
        backend="api", correctionsAvailable=True,
        correctionsGatewayLabel="Active runtime gateway · isolated test",
        corrections=[dict(id=str(index), source_phrase=f"heard phrase {index}",
                          replacement_phrase=f"replacement {index}", scope="user",
                          enabled=True, priority=0) for index in range(12)],
    )
    errors = []
    previous = qInstallMessageHandler(lambda _kind, _context, message: errors.append(str(message))
                                     if ".qml:" in str(message) else None)
    engine = QQmlApplicationEngine()
    engine.setInitialProperties({"backend": bridge})
    try:
        engine.load(QUrl.fromLocalFile(str(ROOT / "ui/aurora/Main.qml")))
        assert engine.rootObjects(), errors
        window = engine.rootObjects()[0]
        window.setMinimumWidth(640)
        window.setMinimumHeight(480)
        window.resize(640, 480)
        window.setProperty("currentPage", "Corrections")
        QTest.qWait(100)
        scroller = window.findChild(QQuickItem, "settingsScroller")
        assert scroller and scroller.property("contentHeight") > scroller.height()

        # Select a real rule through its production signal, then focus a footer
        # action that starts far below the constrained viewport.
        rule = visual_child(window.contentItem(), "correctionRule-0")
        assert rule and QMetaObject.invokeMethod(rule, "clicked", Qt.ConnectionType.DirectConnection)
        delete = window.findChild(QQuickItem, "deleteCorrectionButton")
        assert delete and delete.isEnabled()
        delete.forceActiveFocus(Qt.FocusReason.TabFocusReason)
        QTest.qWait(20)
        assert delete.hasActiveFocus()
        assert scroller.property("contentY") > 0
        local = delete.mapToItem(scroller, 0, 0)
        assert 0 <= local.y() <= scroller.height() - delete.height()

        # Returning to the first field must reveal the editor again, without
        # triggering any gateway request or mutation in the offline bridge.
        source = window.findChild(QQuickItem, "correctionSourceField")
        source.forceActiveFocus(Qt.FocusReason.BacktabFocusReason)
        QTest.qWait(20)
        local = source.mapToItem(scroller, 0, 0)
        assert source.hasActiveFocus()
        assert 0 <= local.y() <= scroller.height() - source.height()
        assert not bridge._mutation_running and not bridge._mutation_queue
        assert not errors, errors
        window.hide()
    finally:
        engine.deleteLater()
        app.sendPostedEvents(None, QEvent.Type.DeferredDelete)
        app.processEvents()
        bridge.close()
        qInstallMessageHandler(previous)
