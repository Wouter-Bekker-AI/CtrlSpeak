"""Qt-owned, non-activating review panel and transparent highlight."""
from PySide6.QtCore import QRect, Qt, QUrl
from PySide6.QtGui import QColor, QCursor, QGuiApplication
from PySide6.QtQuick import QQuickView

from utils.config_paths import get_app_base_dir


def display_bounds(rect):
    # UIA returns physical pixels. On Windows, Qt scales screen sizes but
    # retains the native origin of each monitor, including negative origins.
    x, y, w, h = rect
    for screen in QGuiApplication.screens():
        native = screen.geometry()
        ratio = screen.devicePixelRatio()
        left, top = native.x(), native.y()
        if (left <= x < left + native.width() * ratio and
                top <= y < top + native.height() * ratio):
            return QRect(left + round((x-left)/ratio), top + round((y-top)/ratio),
                         max(1, round(w/ratio)), max(1, round(h/ratio)))
    return QRect()


def view(name, passive=False):
    window = QQuickView()
    window.setFlags(Qt.Tool | Qt.FramelessWindowHint | Qt.WindowStaysOnTopHint |
                    Qt.WindowDoesNotAcceptFocus | (Qt.WindowTransparentForInput if passive else Qt.WindowFlags()))
    window.setColor(QColor("transparent"))
    window.setResizeMode(QQuickView.SizeRootObjectToView)
    window.setSource(QUrl.fromLocalFile(str(get_app_base_dir() / "ui/aurora" / name)))
    if window.status() == QQuickView.Error:
        raise RuntimeError(str(window.errors()))
    return window


class CommandPanel:
    def __init__(self, commands):
        self.commands = commands
        self.panel = view("CommandPanel.qml")
        self.outline = view("CommandHighlight.qml", True)
        self.panel.rootObject().approve.connect(commands.approve)
        self.panel.rootObject().dismiss.connect(commands.cancel)
        self.last = None
        self.screen = None

    def refresh(self):
        info = self.commands.snapshot()
        if info == self.last:
            return
        self.last = info
        if not info["visible"]:
            self.panel.hide()
            self.outline.hide()
            self.commands.panel = None
            return
        if not self.panel.isVisible() or self.screen not in QGuiApplication.screens():
            self.screen = QGuiApplication.screenAt(QCursor.pos()) or QGuiApplication.primaryScreen()
        area = self.screen.availableGeometry()
        review = info["phase"] in ("review", "verify")
        multi = len(info.get("steps", [])) > 1
        w, h = min(430, area.width()), (245 if multi else 188) if review else 166
        rect = display_bounds(info["rect"]) if info["rect"] else QRect()
        x, y = area.right() - w - 18, area.bottom() - h - 18
        if rect.isValid() and rect.intersects(QRect(x, y, w, h)):
            y = area.top() + 18
        self.panel.rootObject().setProperty("info", info)
        self.panel.setGeometry(x, y, w, h)
        self.panel.show()
        origin = self.screen.geometry().topLeft()
        scale = self.screen.devicePixelRatio()
        self.commands.panel = (origin.x()+round((x-origin.x())*scale), origin.y()+round((y-origin.y())*scale),
                               round(w*scale), round(h*scale)) if review else None
        if rect.isValid():
            self.outline.setGeometry(rect.adjusted(-5, -5, 5, 5))
            self.outline.show()
        else:
            self.outline.hide()

    def dispose(self):
        for window in (self.panel, self.outline):
            window.hide()
            window.deleteLater()
