"""Focus-safe Aurora Glass overlay; presentation only, never capture ownership."""
from __future__ import annotations

import math
import sys
from typing import Mapping

from PySide6.QtCore import QObject, Property, QThread, QTimer, QUrl, Qt, Signal
from PySide6.QtGui import QColor, QCursor, QGuiApplication
from PySide6.QtQuick import QQuickView

from utils.config_paths import app_icon_path, get_app_base_dir, get_logger
from utils.ui_state import UiPhase, dictation_presentation
from utils.ui_preferences import microphone_level_label

logger = get_logger(__name__)


def waveform_bar_levels(samples, *, count=18, fallback=0.0):
    """Consume real PCM immediately; silence stays flat and no samples are held."""
    count = max(1, int(count))
    try:
        source = samples.ravel() if hasattr(samples, "ravel") else samples
        values = [abs(float(value)) for value in source]
        values = [value for value in values if math.isfinite(value)]
    except (TypeError, ValueError, OverflowError):
        values = []
    if not values:
        # A measured level is still valid when a PCM buffer is unavailable.
        level = float(fallback)
        level = max(0., min(1., level)) if math.isfinite(level) else 0.
        return (level,) * count
    peak = max(values)
    if peak > 1.:
        values = [value / peak for value in values]
    return tuple(math.sqrt(max(values[index * len(values) // count:(index + 1) * len(values) // count], default=0.))
                 for index in range(count))


def overlay_rectangle(left: int, top: int, width: int, height: int, *, live: bool) -> tuple[int, int, int, int]:
    """Fit logical Qt pixels inside one monitor's available work area."""
    width, height = max(1, width), max(1, height)
    margin = min(20, max(0, (width - 1) // 2))
    w, h = min(620, width - margin * 2), min(108, height)
    edge = min(34, max(0, (height - h) // 2))
    return left + (width - w) // 2, top + edge if live else top + height - h - edge, w, h


def overlay_state(snapshot, status: Mapping | None, *, samples=(), reduced_motion=False) -> dict:
    """Translate canonical operational state to QML, excluding content/secrets.

    Live can process a phrase while still capturing. The persistent session's
    mute/keyboard/finishing state always wins over the most recent phrase phase.
    """
    presentation = dictation_presentation(status)
    persistent = presentation.active and presentation.mode != "hold"
    phase = snapshot.phase.value
    listening = snapshot.phase is UiPhase.RECORDING
    muted = editing = False
    title, detail, hint = snapshot.headline, snapshot.detail, ""
    if persistent:
        title, detail, hint = presentation.headline, presentation.detail, presentation.hint
        muted, editing = presentation.muted, presentation.editing
        listening = not presentation.freeze_waveform
        phase = "muted" if muted else "paused" if editing else "error" if presentation.notice else "recording" if listening else "finishing"
    elif listening:
        title = "Listening"
        hint = presentation.hint if presentation.active else "Release Right Ctrl to transcribe"
    elif snapshot.phase is UiPhase.PROCESSING:
        # Snapshot stage text is already allowlisted; don't infer provider use.
        hint = "Cancel from tray"
    elif snapshot.phase is UiPhase.SUCCESS and snapshot.provider:
        detail = f"Inserted · {snapshot.provider.display_name} · {snapshot.provider.latency_label}"
        if snapshot.degraded:
            detail += " · fallback"
    return {
        "phase": phase, "title": title, "detail": detail, "hint": hint,
        "elapsed": snapshot.elapsed_label, "listening": listening,
        "muted": muted, "editing": editing,
        "processing": phase in {"processing", "finishing"},
        "levelLabel": microphone_level_label(snapshot.level_dbfs) if listening else "",
        "level": max(0.0, min(1.0, snapshot.level_fraction)) if listening else 0.0,
        "bars": list(waveform_bar_levels(samples, count=18, fallback=snapshot.level_fraction)) if listening else [0.0] * 18,
        "reducedMotion": bool(reduced_motion),
    }


class OverlayModel(QObject):
    changed = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self._state = {"phase": "idle", "title": "Ready to dictate", "detail": "", "hint": "",
                       "elapsed": "", "listening": False, "muted": False, "editing": False,
                       "processing": False, "levelLabel": "", "level": 0.0,
                       "bars": [0.0] * 18, "reducedMotion": False}

    @Property("QVariantMap", notify=changed)
    def state(self):
        return self._state

    def update(self, state):
        if state != self._state:
            self._state = state
            self.changed.emit()


def _active_screen(application):
    """Prefer the Windows foreground monitor; cursor screen is an X11 fallback."""
    if sys.platform.startswith("win"):
        try:
            import ctypes
            from ctypes import wintypes

            class MonitorInfo(ctypes.Structure):
                _fields_ = [("cbSize", wintypes.DWORD), ("monitor", wintypes.RECT),
                            ("work", wintypes.RECT), ("flags", wintypes.DWORD),
                            ("device", wintypes.WCHAR * 32)]

            user32 = ctypes.windll.user32
            user32.GetForegroundWindow.restype = wintypes.HWND
            user32.MonitorFromWindow.argtypes = [wintypes.HWND, wintypes.DWORD]
            user32.MonitorFromWindow.restype = wintypes.HANDLE
            user32.GetMonitorInfoW.argtypes = [wintypes.HANDLE, ctypes.POINTER(MonitorInfo)]
            info = MonitorInfo()
            info.cbSize = ctypes.sizeof(info)
            monitor = user32.MonitorFromWindow(user32.GetForegroundWindow(), 2)
            if user32.GetMonitorInfoW(monitor, ctypes.byref(info)):
                name = info.device.casefold()
                for screen in application.screens():
                    if screen.name().casefold() == name:
                        return screen
        except Exception:
            logger.debug("Foreground screen unavailable; using Qt screen", exc_info=True)
    return application.screenAt(QCursor.pos()) or application.primaryScreen()


class QtOverlay(QObject):
    """One reusable noninteractive window. All public methods run on GUI thread."""

    def __init__(self, application=None, *, snapshot_provider=None, dictation_status_provider=None,
                 waveform_provider=None):
        application = application or QGuiApplication.instance()
        if application is None:
            raise RuntimeError("QtOverlay requires the desktop QApplication")
        super().__init__(application)
        self.application = application
        self.snapshot_provider = snapshot_provider
        self.dictation_status_provider = dictation_status_provider
        self.waveform_provider = waveform_provider
        self.model = OverlayModel(self)
        self.window = None
        self._timer = QTimer(self)
        self._timer.setInterval(50)
        self._timer.timeout.connect(self.refresh)
        self._close_timer = QTimer(self)
        self._close_timer.setSingleShot(True)
        self._close_timer.timeout.connect(self._hide_now)
        self._session_live = None
        self._screen = None

    def _assert_thread(self):
        if QThread.currentThread() != self.thread():
            raise RuntimeError("Overlay must be changed on the Qt owner thread")

    def _providers(self):
        if self.snapshot_provider is not None and self.dictation_status_provider is not None:
            return self.snapshot_provider, self.dictation_status_provider
        from utils import system
        snapshot = self.snapshot_provider or system.transcription_ui_session.snapshot
        status = self.dictation_status_provider or system.get_dictation_status
        return snapshot, status

    def is_open(self):
        return self.window is not None and self.window.isVisible()

    def _create_window(self):
        if self.window is not None:
            return
        window = QQuickView()
        window.setTitle("CtrlSpeak Aurora overlay")
        # Set before mapping. Never requestActivate/raise/focus an overlay.
        window.setFlags(Qt.Tool | Qt.FramelessWindowHint | Qt.WindowStaysOnTopHint |
                        Qt.WindowDoesNotAcceptFocus | Qt.WindowTransparentForInput)
        window.setColor(QColor("transparent"))
        window.setResizeMode(QQuickView.SizeRootObjectToView)
        window.rootContext().setContextProperty("overlayModel", self.model)
        icon = get_app_base_dir() / "assets" / "aurora" / "microphone-tile.png"
        window.rootContext().setContextProperty("brandIcon", QUrl.fromLocalFile(str(icon if icon.is_file() else app_icon_path())).toString())
        window.setSource(QUrl.fromLocalFile(str(get_app_base_dir() / "ui" / "aurora" / "Overlay.qml")))
        if window.status() == QQuickView.Error:
            errors = "; ".join(error.toString() for error in window.errors())
            window.deleteLater()
            raise RuntimeError(f"Unable to load Aurora overlay: {errors}")
        self.window = window

    def show(self, provider=None):
        self._assert_thread()
        self._close_timer.stop()  # New recording invalidates old terminal dismissal.
        if provider is not None:
            self.waveform_provider = provider
        from utils import config_paths
        _, get_status = self._providers()
        status = get_status()
        continuous = status.get("active") is True and status.get("mode") in {"live", "hands_free"}
        with config_paths.settings_lock:
            enabled = bool(config_paths.settings.get("overlay_enabled", True))
        if not enabled and not continuous:
            self._hide_now()
            return
        self._create_window()
        live = continuous and status.get("mode") == "live"
        if not self.is_open() or live != self._session_live:
            self._screen = _active_screen(self.application)
            bounds = self._screen.availableGeometry()
            self.window.setGeometry(*overlay_rectangle(bounds.x(), bounds.y(), bounds.width(), bounds.height(), live=live))
            self._session_live = live
        self.refresh()
        self.window.show()
        self._timer.start()

    def set_waveform_provider(self, provider):
        self.waveform_provider = provider
        self.show()

    def set_processing(self, message="Transcribing"):
        del message  # Copy comes exclusively from safe canonical snapshots.
        self._assert_thread()
        if not self.is_open():
            self.show()
            return
        # Preserve a completed Live capsule's top anchor until dismissal.
        # Only a new capture should choose another monitor or bottom anchor.
        self._close_timer.stop()
        self.refresh()
        self._timer.start()

    def refresh(self):
        self._assert_thread()
        from utils import config_paths
        get_snapshot, get_status = self._providers()
        snapshot, status = get_snapshot(), get_status()
        presentation = dictation_presentation(status)
        continuous = presentation.active and presentation.mode != "hold"
        listening = not presentation.freeze_waveform if continuous else snapshot.phase is UiPhase.RECORDING
        samples = ()
        # Never read the microphone buffer while muted, editing or finishing.
        if listening:
            provider = self.waveform_provider
            if provider is None:
                from utils import system
                provider = lambda: system.get_recent_waveform(500)
            try:
                samples = provider()
            except Exception:
                logger.debug("Waveform unavailable", exc_info=True)
        with config_paths.settings_lock:
            reduced_motion = config_paths.settings.get("reduced_motion", False)
        self.model.update(overlay_state(snapshot, status, samples=samples, reduced_motion=reduced_motion))

    def hide(self, delay_ms=0):
        self._assert_thread()
        self._close_timer.stop()
        if delay_ms > 0:
            self._close_timer.start(max(0, int(delay_ms)))
        else:
            self._hide_now()

    def _hide_now(self):
        self._close_timer.stop()
        self._timer.stop()
        if self.window is not None:
            self.window.hide()

    def close(self, *, delay_ms=0):
        self.hide(delay_ms)

    def dispose(self):
        self.hide()
        if self.window is not None:
            # Release QML bindings/animation before the model or QApplication.
            self.window.setSource(QUrl())
            self.window.deleteLater()
            self.window = None
