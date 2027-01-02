"""Qt Quick presentation owner. All GUI objects belong to the main thread.

Workers continue using system.management_ui_queue. The small scheduler keeps
existing delayed lifecycle callbacks working without a second GUI event loop.
"""
from __future__ import annotations

import os
from pathlib import Path
from queue import Empty
import sys
import threading

from utils.config_paths import app_icon_path, get_app_base_dir, get_logger
from utils.version import APP_VERSION

logger = get_logger(__name__)
application = None
scheduler = None
# Compatibility name for engine callers; this is a Qt timer scheduler, never Tk.
tk_root = None
management_window = None
tray_flyout = None
correction_submission_dialog = None
_windows_power_monitor = None
_queue_timer = None
_overlay = None
_lockout = None
_notifications = []
_command_panel = None
_management_thread_ident = None
_management_thread_ready = threading.Event()


class GuiScheduler:
    def __init__(self, app):
        self.app = app
        self.timers = {}
        self.serial = 0

    def after(self, delay, callback):
        from PySide6.QtCore import QTimer
        if not is_management_ui_thread():
            raise RuntimeError("GUI timers must be scheduled on the GUI thread")
        self.serial += 1
        token = self.serial
        timer = QTimer(self.app)
        timer.setSingleShot(True)
        def fire():
            self.timers.pop(token, None)
            timer.deleteLater()
            callback()
        timer.timeout.connect(fire)
        self.timers[token] = timer
        timer.start(max(0, int(delay)))
        return token

    def after_cancel(self, token):
        timer = self.timers.pop(token, None)
        if timer is not None:
            timer.stop()
            timer.deleteLater()

    def winfo_exists(self):
        return application is not None

    def quit(self):
        self.app.quit()


def configure_process_dpi_awareness():
    # Qt 6 performs per-monitor scaling before creating native windows.
    return True


def get_application():
    ensure_management_ui_thread()
    return application


def ensure_management_ui_thread():
    global application, scheduler, tk_root, _queue_timer, _management_thread_ident, _windows_power_monitor
    if application is not None:
        return
    if threading.current_thread() is not threading.main_thread():
        if not _management_thread_ready.wait(5):
            raise RuntimeError("Qt must be initialized on the main thread before starting workers")
        return
    from PySide6.QtCore import QTimer
    from PySide6.QtGui import QIcon, QPalette, QColor
    from PySide6.QtWidgets import QApplication
    from PySide6.QtQuickControls2 import QQuickStyle
    QQuickStyle.setStyle("Basic")
    application = QApplication.instance() or QApplication(["CtrlSpeak"])
    application.setApplicationName("CtrlSpeak")
    application.setOrganizationName("TrueAI")
    application.setApplicationVersion(APP_VERSION)
    application.setQuitOnLastWindowClosed(False)
    application.setWindowIcon(QIcon(str(app_icon_path())))
    application.setStyle("Fusion")
    palette = QPalette()
    for role, colour in ((QPalette.Window, "#f0f3ff"), (QPalette.WindowText, "#101b48"),
                         (QPalette.Base, "#ffffff"), (QPalette.Text, "#101b48"),
                         (QPalette.Button, "#e9efff"), (QPalette.ButtonText, "#101b48"),
                         (QPalette.Highlight, "#1755eb"), (QPalette.HighlightedText, "#ffffff")):
        palette.setColor(role, QColor(colour))
    application.setPalette(palette)
    _management_thread_ident = threading.get_ident()
    scheduler = tk_root = GuiScheduler(application)
    if sys.platform == "win32":
        from utils.windows_power import WindowsPowerMonitor
        try:
            _windows_power_monitor = WindowsPowerMonitor()
        except Exception:
            logger.exception("Windows resume notifications could not be initialized")
    _queue_timer = QTimer(application)
    _queue_timer.timeout.connect(_process_management_queue)
    _queue_timer.start(80)
    _management_thread_ready.set()


def is_management_ui_thread():
    return _management_thread_ident == threading.get_ident()


def _ensure_command_panel(commands=None):
    """Create and refresh the passive floating Agent Bar as soon as Commands or Assistant is enabled."""
    global _command_panel
    if commands is None:
        from utils import system
        commands = getattr(system, "commands", None)
    assistant_on = bool(getattr(getattr(commands, "assistant", None), "enabled", False))
    if commands and (_command_panel or commands.enabled or assistant_on):
        try:
            if _command_panel is None:
                from utils.command_panel import CommandPanel
                _command_panel = CommandPanel(commands)
            _command_panel.refresh()
            return True
        except Exception:
            logger.exception("Commands disabled after presentation failure")
            commands.configure(False, False, False, commands.key)
            if _command_panel:
                _command_panel.dispose()
                _command_panel = None
    return False


def _bootstrap_startup_surfaces():
    """Initialize AuroraBridge silently on startup so Assistant & floating Agent Bar appear with zero clicks."""
    global management_window
    from utils import system
    try:
        with system.settings_lock:
            auto_enable = bool(system.settings.get("assistant_auto_enable", True))
        if auto_enable and (management_window is None or management_window._disposed):
            management_window = ManagementWindow(getattr(system, "_tray_icon", None), show=False)
    except Exception:
        logger.debug("Silent startup AuroraBridge bootstrap skipped", exc_info=True)
    _ensure_command_panel(getattr(system, "commands", None))


def _process_management_queue():
    from utils import system
    _ensure_command_panel(getattr(system, "commands", None))
    if _windows_power_monitor is not None and _windows_power_monitor.edge.take():
        system.request_windows_listener_recovery()
    # Bound each turn so an active worker cannot starve input/rendering.
    for _ in range(100):
        try:
            callback, args, kwargs = system.management_ui_queue.get_nowait()
        except Empty:
            break
        try:
            callback(*args, **kwargs)
        except Exception:
            logger.exception("Management UI task failed")


def _call_on_management_ui(callback, *, log_message="GUI dispatch failed"):
    if is_management_ui_thread():
        callback()
    else:
        from utils.system import enqueue_management_task
        enqueue_management_task(callback)


def pump_management_events_once():
    if not is_management_ui_thread():
        raise RuntimeError("GUI events must be pumped on the main thread")
    _process_management_queue()
    application.processEvents()


def run_management_ui_loop():
    from PySide6.QtCore import QTimer
    ensure_management_ui_thread()
    QTimer.singleShot(0, _bootstrap_startup_surfaces)
    try:
        application.exec()
    finally:
        _teardown_management_ui()


def _teardown_management_ui():
    global _command_panel
    if _command_panel:
        _command_panel.commands.cancel()
        _command_panel.dispose()
        _command_panel = None
    global management_window, tray_flyout, _overlay, _windows_power_monitor, _lockout
    for notice in tuple(_notifications):
        notice.close()
        notice.deleteLater()
    _notifications.clear()
    if _lockout is not None:
        _lockout.close()
        _lockout.deleteLater()
        _lockout = None
    for surface in (tray_flyout, management_window):
        if surface is not None:
            surface.dispose()
    tray_flyout = management_window = None
    if _overlay is not None:
        _overlay.dispose()
        _overlay = None
    if _windows_power_monitor is not None:
        _windows_power_monitor.close()
        _windows_power_monitor = None
    if _queue_timer is not None:
        _queue_timer.stop()
    if scheduler is not None:
        for token in tuple(scheduler.timers):
            scheduler.after_cancel(token)


def request_management_ui_shutdown():
    if application is not None:
        _call_on_management_ui(application.quit)


def ask_confirmation(title, message, parent=None):
    from PySide6.QtWidgets import QMessageBox
    ensure_management_ui_thread()
    # QQuickWindow is not a QWidget; use an application-modal native Qt dialog.
    box = QMessageBox(QMessageBox.Question, title, message,
                      QMessageBox.Yes | QMessageBox.No)
    from PySide6.QtCore import Qt
    box.setTextFormat(Qt.PlainText)
    box.setDefaultButton(QMessageBox.No)
    return box.exec() == QMessageBox.Yes


def show_startup_error(title, message):
    from PySide6.QtWidgets import QMessageBox
    ensure_management_ui_thread()
    from PySide6.QtCore import Qt
    box = QMessageBox(QMessageBox.Critical, title, message, QMessageBox.Ok)
    box.setTextFormat(Qt.PlainText)
    box.exec()


def confirm_live_dictation(parent=None):
    from utils import system
    if sys.platform != "win32":
        show_startup_error("Live Dictation requires Windows",
                           "Live Dictation needs Windows physical-input safeguards. Hold to Talk and Hands-free remain available on X11 desktops.")
        return False
    with system.settings_lock:
        if system.settings.get("dictation_live_enabled") is True:
            return True
    if not ask_confirmation("Enable Live Dictation?",
        "Live Dictation inserts stable phrases using your selected provider route; frequent cloud requests may incur API charges.\n\n"
        "Mute stops new audio retention and text delivery. Editing can hold results for Copy/Discard. "
        "AnyDesk cannot reveal every remote text field; use a blank editor for your first test. No Enter key is sent.\n\nEnable Live Dictation?", parent):
        return False
    with system.settings_lock:
        system.settings["dictation_live_enabled"] = True
    if not system.save_settings():
        with system.settings_lock:
            system.settings["dictation_live_enabled"] = False
        show_startup_error("Preference not saved", "Live Dictation remains disabled. Check the CtrlSpeak log.")
        return False
    return True


class ManagementWindow:
    def __init__(self, icon=None, *, offline=False, show=True):
        from PySide6.QtCore import QUrl
        from PySide6.QtQml import QQmlApplicationEngine
        from utils.qt_bridge import AuroraBridge
        ensure_management_ui_thread()
        self.icon = icon
        self.bridge = AuroraBridge(offline=offline)
        self.bridge.requestAction.connect(self._handle_action)
        self.engine = QQmlApplicationEngine()
        self.engine.setInitialProperties({"backend": self.bridge})
        self.engine.load(QUrl.fromLocalFile(str(get_app_base_dir() / "ui/aurora/Main.qml")))
        if not self.engine.rootObjects():
            self.bridge.stop()
            raise RuntimeError("Aurora Glass could not load its QML interface")
        self.window = self.engine.rootObjects()[0]
        from PySide6.QtCore import QPoint
        from PySide6.QtGui import QCursor
        screen = application.screenAt(QCursor.pos()) or application.primaryScreen()
        if screen is not None:
            available = screen.availableGeometry()
            self.window.setScreen(screen)
            preferred = (self.window.width(), self.window.height())
            # Fit before creating the HWND: Windows rejects oversized initial
            # frames on small/high-DPI monitors even when the window is hidden.
            safe_width = max(1, available.width() - 32)
            safe_height = max(1, available.height() - 64)
            self.window.setMinimumWidth(min(900, safe_width))
            self.window.setMinimumHeight(min(620, safe_height))
            self.window.resize(min(preferred[0], safe_width), min(preferred[1], safe_height))
            self.window.create()
            frame = self.window.frameMargins()
            # Some X11 window managers report zero margins until first map.
            # Keep a conservative decoration reserve in that case as well.
            max_width = max(1, available.width() - max(32, frame.left() + frame.right()) - 16)
            max_height = max(1, available.height() - max(64, frame.top() + frame.bottom()) - 16)
            self.window.setMinimumWidth(min(900, max_width))
            self.window.setMinimumHeight(min(620, max_height))
            width, height = min(preferred[0], max_width), min(preferred[1], max_height)
            self.window.resize(width, height)
            self.window.setFramePosition(QPoint(
                available.left() + max(0, (available.width() - width - frame.left() - frame.right()) // 2),
                available.top() + max(0, (available.height() - height - frame.top() - frame.bottom()) // 2),
            ))
        self._disposed = False
        if show:
            self.window.show()

    def is_open(self):
        return not self._disposed and self.window.isVisible()

    def close(self):
        if not self._disposed:
            self.window.hide()

    hide = close

    def bring_to_front(self):
        self.window.showNormal()
        self.window.raise_()
        self.window.requestActivate()

    def refresh_status(self):
        self.bridge.refresh()

    def check_for_updates(self):
        self.bridge.action("checkUpdates")

    def show_capture_preferences(self):
        self.window.setProperty("currentPage", "Capture")

    def dispose(self):
        if self._disposed:
            return
        self._disposed = True
        self.bridge.stop()
        self.window.hide()
        self.engine.deleteLater()
        self.bridge.deleteLater()

    def _handle_action(self, action):
        from utils import system
        if action.startswith("confirm:"):
            key = action.partition(":")[2]
            state = self.bridge.state
            if ask_confirmation(state.get("confirmationTitle", "Confirm"), state.get("confirmationMessage", "Continue?")):
                self.bridge.confirmAction(key)
            else:
                self.bridge.cancelConfirmation()
            return
        if action == "hide":
            self.close()
            if tray_flyout is not None:
                tray_flyout.close()
        elif action in {"startHandsFree", "startLive"}:
            system._start_mode_from_tray("live" if action == "startLive" else "hands_free")
        elif action == "openAgentBar":
            if tray_flyout is not None:
                tray_flyout.close()
            _activate_agent_bar(self.bridge)
        elif action == "openKeyPhrases":
            if tray_flyout is not None:
                tray_flyout.close()
            self.window.setProperty("currentPage", "Key Phrases")
            self.bring_to_front()
        elif action.startswith("open") and action[4:] in {"Capture", "Guide", "Commands", "Transcription", "Routing", "Corrections", "Updates", "System"}:
            if tray_flyout is not None:
                tray_flyout.close()
            self.window.setProperty("currentPage", action[4:])
            self.bring_to_front()
        elif action in {"quit", "updateShutdown"}:
            system.shutdown_all()
            system.release_single_instance_lock()
            if self.icon is not None:
                self.icon.stop()
        elif action in {"startClient", "stopClient", "refreshServers"}:
            def work():
                try:
                    if action == "startClient":
                        system.start_client_listener()
                    elif action == "stopClient":
                        system.stop_client_listener()
                    else:
                        system.manual_discovery_refresh()
                except Exception:
                    logger.exception("Runtime control failed: %s", action)
                    system.notify("The requested operation failed. Check the CtrlSpeak log.")
                finally:
                    system.enqueue_management_task(self.bridge.refresh)
            threading.Thread(target=work, name="CtrlSpeakRuntimeControl", daemon=True).start()
        elif action == "openLogs":
            from PySide6.QtGui import QDesktopServices
            from PySide6.QtCore import QUrl
            from utils.config_paths import get_logs_dir
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(get_logs_dir())))


class QtTrayFlyout:
    def __init__(self, icon=None, bridge=None):
        from PySide6.QtCore import Qt, QUrl
        from PySide6.QtGui import QColor
        from PySide6.QtQuick import QQuickView
        ensure_management_ui_thread()
        self.owner = None
        if bridge is None:
            self.owner = ManagementWindow(icon, show=False)
            bridge = self.owner.bridge
        self.bridge = bridge
        self.window = QQuickView()
        self.window.setFlags(Qt.Tool | Qt.FramelessWindowHint | Qt.WindowStaysOnTopHint)
        self.window.setColor(QColor("transparent"))
        self.window.setResizeMode(QQuickView.SizeRootObjectToView)
        self.window.setInitialProperties({"backend": bridge})
        self.window.setSource(QUrl.fromLocalFile(str(get_app_base_dir() / "ui/aurora/TrayPanel.qml")))
        if self.window.status() == QQuickView.Error:
            raise RuntimeError("Aurora quick panel could not load")
        self.window.resize(408, 756)
        self._disposed = False

    def is_open(self):
        return not self._disposed and self.window.isVisible()

    def toggle(self):
        if self.is_open():
            self.close()
            return
        from PySide6.QtGui import QCursor
        screen = application.screenAt(QCursor.pos()) or application.primaryScreen()
        rect = screen.availableGeometry()
        self.window.resize(min(408, max(1, rect.width() - 32)), min(756, max(1, rect.height() - 32)))
        self.window.setPosition(max(rect.left(), rect.right() - self.window.width() - 16), max(rect.top(), rect.bottom() - self.window.height() - 16))
        self.window.show()
        self.window.raise_()
        self.window.requestActivate()
        self.bridge.refresh()

    def close(self):
        if not self._disposed:
            self.window.hide()

    def dispose(self):
        if self._disposed:
            return
        self._disposed = True
        self.window.hide()
        self.window.deleteLater()
        if self.owner is not None:
            self.owner.dispose()


def _show_management_window(icon=None):
    global management_window
    if management_window is None or management_window._disposed:
        management_window = ManagementWindow(icon)
    else:
        management_window.bring_to_front()
        management_window.refresh_status()


def _show_management_page(icon, page_name):
    _show_management_window(icon)
    management_window.window.setProperty("currentPage", "Capture" if page_name == "Capture preferences" else page_name)


def _show_tray_flyout(icon=None):
    global tray_flyout, management_window
    if management_window is None or management_window._disposed:
        management_window = ManagementWindow(icon, show=False)
    if tray_flyout is None:
        tray_flyout = QtTrayFlyout(icon, management_window.bridge)
    tray_flyout.toggle()


def _open_and_check_updates(icon=None):
    _show_management_page(icon, "Updates")
    management_window.check_for_updates()


def _show_correction_submission_dialog(icon=None):
    _show_management_page(icon, "Corrections")


def _open_commands_page(icon=None):
    _show_management_page(icon, "Commands")


def _open_key_phrases_page(icon=None):
    _show_management_page(icon, "Key Phrases")


def _handle_key_phrase_prompt(prompt_text):
    """Run a voice key-phrase Assistant Prompt macro safely on the Qt main thread."""
    global _command_panel
    from utils import system
    raw = str(prompt_text or "").strip()
    if raw.lower().startswith("prompt:"):
        raw = raw[7:].strip()
    if not raw or len(raw) > 300:
        return False
    commands = getattr(system, "commands", None)
    if not commands or commands.busy() or not bool(getattr(system, "client_enabled", False)):
        return False
    if not commands.assistant.enabled:
        bridge = management_window.bridge if (management_window is not None and not management_window._disposed) else None
        if bridge is not None and hasattr(bridge, "setAssistant"):
            bridge.setAssistant(True)
        else:
            if not commands.enabled:
                commands.configure(True, True, True, commands.key)
            with commands.lock:
                commands.assistant.enabled = bool(commands.enabled)
                effective = getattr(commands, "effective_task_provider", None)
                if callable(effective) and effective(force=True):
                    commands.assistant.tasks = True
    if not commands.assistant.enabled:
        return False
    if _command_panel is None:
        from utils.command_panel import CommandPanel
        _command_panel = CommandPanel(commands)
    started = bool(commands.run_text(raw))
    _command_panel.refresh()
    return started


run_agent_prompt = _handle_key_phrase_prompt


def _handle_key_phrase_action(action_id):
    """Execute a built-in CtrlSpeak internal key-phrase action or prompt macro on the Qt main thread."""
    from utils import system
    raw = str(action_id or "").strip()
    if raw.lower().startswith("prompt:"):
        return _handle_key_phrase_prompt(raw)
    action = raw.lower()
    if action == "action:agent_bar":
        return bool(_open_agent_bar())
    if action == "action:agent_listen":
        commands = getattr(system, "commands", None)
        if not commands:
            return False
        if not commands.assistant.enabled:
            bridge = management_window.bridge if (management_window is not None and not management_window._disposed) else None
            if not _activate_agent_bar(bridge):
                return False
        commands.listen()
        if _command_panel is not None:
            _command_panel.refresh()
        return True
    if action == "action:stop_agent":
        commands = getattr(system, "commands", None)
        if not commands:
            return False
        commands.cancel()
        if _command_panel is not None:
            _command_panel.refresh()
        return True
    if action == "action:toggle_hands_free":
        controller = getattr(system, "_dictation_controller", None)
        if controller is not None and controller.busy():
            system.finish_dictation_mode()
            return True
        return bool(system.start_dictation_mode("hands_free"))
    return False


def _activate_agent_bar(bridge=None):
    global _command_panel
    from utils import system
    commands = getattr(system, "commands", None)
    if not commands:
        return False
    if bridge is not None and not commands.assistant.enabled and hasattr(bridge, "setAssistant"):
        bridge.setAssistant(True)
    elif not commands.assistant.enabled and system.client_enabled and not commands.busy():
        if not commands.enabled:
            commands.configure(True, True, True, commands.key)
        with commands.lock:
            commands.assistant.enabled = bool(commands.enabled)
            effective = getattr(commands, "effective_task_provider", None)
            if callable(effective) and effective(force=True):
                commands.assistant.tasks = True
    if not commands.assistant.enabled:
        return False
    if _command_panel is None:
        from utils.command_panel import CommandPanel
        _command_panel = CommandPanel(commands)
    _command_panel.refresh()
    _command_panel.toggle_agent_bar()
    return True


def _open_agent_bar(icon=None):
    if tray_flyout is not None:
        tray_flyout.close()
    bridge = management_window.bridge if (management_window is not None and not management_window._disposed) else None
    return _activate_agent_bar(bridge)


def describe_server_status():
    from utils import system
    with system.settings_lock:
        mode = system.settings.get("mode")
        port = int(system.settings.get("server_port", 65432))
    server = system.get_last_connected_server()
    if mode == "client_server" and system.server_thread and system.server_thread.is_alive():
        return f"Serving: {server.host if server else system.get_advertised_host_ip()}:{port}"
    return f"Connected: {server.host}:{server.port}" if server else "Not connected"


def show_waveform_overlay(provider):
    global _overlay
    ensure_management_ui_thread()
    from utils.qt_overlay import QtOverlay
    if _overlay is None:
        _overlay = QtOverlay(application)
    _overlay.show(provider)


def set_waveform_processing(message="Transcribing"):
    global _overlay
    if _overlay is None:
        from utils.qt_overlay import QtOverlay
        _overlay = QtOverlay(get_application())
    _overlay.set_processing(message)


def hide_waveform_overlay(delay_ms=0):
    if _overlay is not None:
        _overlay.hide(delay_ms)


def show_notification_popup(title, message):
    from PySide6.QtCore import Qt
    from PySide6.QtWidgets import QLabel
    ensure_management_ui_thread()
    notice = QLabel(f"{title}\n{message}")
    notice.setTextFormat(Qt.PlainText)
    notice.setWordWrap(True)
    notice.setFixedWidth(390)
    notice.setMargin(22)
    notice.setStyleSheet("background:#f3f6ff;color:#101b48;border:1px solid #ccd8f4;border-radius:16px;font-size:14px;")
    notice.setWindowFlags(Qt.ToolTip | Qt.WindowDoesNotAcceptFocus | Qt.WindowTransparentForInput)
    notice.adjustSize()
    rect = application.primaryScreen().availableGeometry()
    notice.move(rect.right() - notice.width() - 24, rect.bottom() - notice.height() - 24)
    _notifications.append(notice)
    notice.show()
    def dismiss():
        notice.close()
        notice.deleteLater()
        if notice in _notifications:
            _notifications.remove(notice)
    scheduler.after(4000, dismiss)


def show_lockout_window(message, cancel_callback=None):
    global _lockout
    from PySide6.QtWidgets import QProgressDialog
    ensure_management_ui_thread()
    if _lockout is None:
        _lockout = QProgressDialog(message, "Cancel" if cancel_callback else "", 0, 0)
        _lockout.setWindowTitle("CtrlSpeak")
        _lockout.setMinimumDuration(0)
        _lockout.setAutoClose(False)
        if cancel_callback:
            _lockout.canceled.connect(cancel_callback)
    else:
        _lockout.setLabelText(message)
    _lockout.show()


def update_lockout_message(message):
    if _lockout is not None:
        _lockout.setLabelText(message)


def close_lockout_window(message=None):
    global _lockout
    old, _lockout = _lockout, None
    if old is not None:
        old.close()
        old.deleteLater()
    if message:
        show_notification_popup("CtrlSpeak", message)


def show_splash_screen(duration_ms):
    from PySide6.QtCore import QEventLoop, QTimer
    from PySide6.QtGui import QPixmap
    from PySide6.QtWidgets import QSplashScreen
    ensure_management_ui_thread()
    tile = get_app_base_dir() / "assets/aurora/microphone-tile.png"
    splash = QSplashScreen(QPixmap(str(tile)).scaledToWidth(180))
    splash.show()
    loop = QEventLoop()
    QTimer.singleShot(max(0, duration_ms), loop.quit)
    loop.exec()
    splash.close()


def prompt_initial_mode():
    from PySide6.QtWidgets import QDialog, QDialogButtonBox, QVBoxLayout, QLabel, QComboBox, QLineEdit
    from utils import net_discovery
    ensure_management_ui_thread()
    dialog = QDialog()
    dialog.setWindowTitle("Welcome to CtrlSpeak")
    dialog.setMinimumWidth(480)
    layout = QVBoxLayout(dialog)
    layout.addWidget(QLabel("Choose where bundled transcription runs."))
    mode = QComboBox()
    mode.addItems(["Connect to another CtrlSpeak server", "Run a server on this computer"])
    layout.addWidget(mode)
    target = QLineEdit()
    target.setPlaceholderText("Server host:port (optional; auto-discovery when blank)")
    host, port = net_discovery.get_preferred_server_settings()
    if host:
        target.setText(f"{host}:{port}")
    layout.addWidget(target)
    error = QLabel()
    layout.addWidget(error)
    buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
    layout.addWidget(buttons)
    def accept():
        if mode.currentIndex() == 0 and target.text().strip():
            try:
                host, port = net_discovery.parse_server_target(target.text().strip())
                net_discovery.set_preferred_server(host, port)
            except ValueError as exc:
                error.setText(str(exc))
                return
        elif mode.currentIndex() == 0:
            net_discovery.clear_preferred_server()
        dialog.accept()
    buttons.accepted.connect(accept)
    buttons.rejected.connect(dialog.reject)
    if dialog.exec() != QDialog.Accepted:
        return None
    return "client" if mode.currentIndex() == 0 else "client_server"


def _ensure_server_mode_model_ready():
    from utils.models import get_current_model_name, model_store_path_for, model_files_present, download_model_with_gui
    name = get_current_model_name()
    return model_files_present(model_store_path_for(name)) or (download_model_with_gui(name, block_during_download=True) and model_files_present(model_store_path_for(name)))


def ensure_mode_selected():
    from utils import system
    system.load_settings()
    with system.settings_lock:
        mode = system.settings.get("mode")
    if mode not in {"client", "client_server"}:
        mode = "client" if system.detect_client_only_build() else prompt_initial_mode()
        if mode is None:
            raise SystemExit(0)
        with system.settings_lock:
            system.settings["mode"] = mode
        if not system.save_settings():
            raise RuntimeError("Unable to save the operating mode")
    if mode == "client_server" and not _ensure_server_mode_model_ready():
        raise SystemExit(0)


def show_post_update_notice(release_metadata):
    from utils import system
    from utils.update_manager import sanitize_release_notes
    version = str(release_metadata.get("version") or APP_VERSION)
    def show():
        with system.settings_lock:
            enabled = system.settings.get("show_whats_new_on_update", True)
            seen = system.settings.get("whats_new_last_seen_version", "")
        if not enabled or seen == version:
            return
        from PySide6.QtWidgets import QMessageBox
        notes = sanitize_release_notes(release_metadata.get("notes"), limit=3000)
        from PySide6.QtCore import Qt
        box = QMessageBox(QMessageBox.Information, "CtrlSpeak updated", f"CtrlSpeak {version} was installed successfully.\n\n{notes}", QMessageBox.Ok)
        box.setTextFormat(Qt.PlainText)
        box.exec()
        with system.settings_lock:
            system.settings["whats_new_last_seen_version"] = version
        system.save_settings()
    _call_on_management_ui(show)


def presentation_self_test():
    """Load the shipped QML without devices, network, or normal startup."""
    if sys.platform.startswith("linux") and not os.environ.get("DISPLAY"):
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    os.environ.setdefault("QT_QUICK_BACKEND", "software")
    from PySide6.QtCore import qVersion
    view = ManagementWindow(offline=True)
    view.close()
    pump_management_events_once()
    view.dispose()
    pump_management_events_once()
    return {"ok": True, "toolkit": "Qt Quick", "qt_version": qVersion(), "qml_loaded": True}
