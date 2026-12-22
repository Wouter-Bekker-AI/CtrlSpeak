"""Qt-owned, non-activating review panel and transparent highlight."""
from PySide6.QtCore import QRect, Qt, QUrl, QTimer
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
        self.panel.rootObject().choose.connect(lambda n, i: commands.assistant.choose(n, i))
        self.dock = view("AssistantDock.qml")
        self.dock.rootObject().pause.connect(commands.cancel)
        self.dock.rootObject().listen.connect(lambda: commands.listen())
        self.dock.rootObject().stop.connect(lambda: commands.configure(False, False, False, commands.key))
        self.pointer = view("AssistantCursor.qml", True)
        self.pointer.resize(96, 96)
        self.tracker = QTimer(self.pointer)
        self.tracker.timeout.connect(self._follow)
        self.tracker.setInterval(13)
        self.ripple = QTimer(self.pointer)
        self.ripple.setSingleShot(True)
        self.ripple.timeout.connect(self.pointer.hide)
        self.numbers = {}
        self.last = None
        self.screen = None

    def _follow(self):
        pos = QCursor.pos()
        self.pointer.setPosition(pos.x()-48, pos.y()-48)

    def _assistant(self, info):
        if not info.get("assistant"):
            self.dock.hide()
            self.pointer.hide()
            self.tracker.stop()
            self.ripple.stop()
            return
        screen = QGuiApplication.screenAt(QCursor.pos()) or QGuiApplication.primaryScreen()
        area = screen.availableGeometry()
        width = min(area.width(), 526)
        self.dock.setGeometry(area.center().x()-width//2, area.bottom()-110, width, 92)
        self.dock.rootObject().setProperty("info", info)
        if info["phase"] in ("choose", "review", "aiming", "verify"):
            self.dock.hide()
        else:
            self.dock.show()
        if info["phase"] == "aiming" and info["visible"]:
            self.ripple.stop()
            self._follow()
            self.pointer.rootObject().setProperty("landed", False)
            self.pointer.show()
            self.tracker.start()
        elif self.tracker.isActive():
            self.tracker.stop()
            self._follow()
            self.pointer.rootObject().setProperty("landed", True)
            self.ripple.start(700)

    def _numbers(self, points):
        groups = {}
        for number, (x, y) in enumerate(points, 1):
            rect = display_bounds((x, y, 1, 1))
            if not rect.isValid():
                continue
            screen = QGuiApplication.screenAt(rect.topLeft())
            if screen:
                p = rect.topLeft() - screen.geometry().topLeft()
                groups.setdefault(screen, []).append(dict(number=number, x=p.x(), y=p.y()))
        for screen in self.numbers.keys() - groups.keys():
            old = self.numbers.pop(screen)
            old.hide()
            old.deleteLater()
        for screen, group in groups.items():
            if screen not in self.numbers:
                self.numbers[screen] = view("AssistantNumbers.qml", True)
            window = self.numbers[screen]
            window.setScreen(screen)
            window.setGeometry(screen.geometry())
            window.rootObject().setProperty("points", group)
            window.show()

    def refresh(self):
        info = self.commands.snapshot()
        if info.get("assistant"):
            # This short-lived line stays in the local dock, outside activity and logging.
            info["heard"] = getattr(self.commands, "task_detail", "") or getattr(self.commands, "heard", "")
            if info["phase"] == "listening" and info["heard"] and info.get("history"):
                info["message"] = info["history"][0]["result"]
        if info.get("assistant") and info["phase"] == "listening":
            self.dock.rootObject().setProperty("level", getattr(self.commands, "level", 0.))
        if info == self.last:
            return
        if info.get("numbers") != (self.last or {}).get("numbers"):
            self._numbers(info.get("numbers") or [])
        self.last = info
        self._assistant(info)
        if not info["visible"] or (info.get("assistant") and info["phase"] in ("listening", "result", "aiming", "checking", "recognizing")):
            if info.get("assistant") and info.get("rect") and info["phase"] == "result":
                self.outline.setGeometry(display_bounds(info["rect"]).adjusted(-5, -5, 5, 5))
                self.outline.show()
                self.panel.hide()
                return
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
        if info.get("runningTask") and review:
            h = 264
        if info.get("choices"):
            review = True
            h = 144 + 47 * len(info["choices"])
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
        self._numbers([])
        self.ripple.stop()
        self.tracker.stop()
        for window in (self.panel, self.outline, self.dock, self.pointer):
            window.hide()
            window.deleteLater()
