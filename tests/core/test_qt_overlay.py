"""Real Qt capsule lifecycle plus truthful, monitor-bounded presentation."""
from dataclasses import replace
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("QT_QUICK_BACKEND", "software")
os.environ.setdefault("QT_QUICK_CONTROLS_STYLE", "Basic")

import threading
from types import SimpleNamespace
import pytest
from PySide6.QtCore import QCoreApplication, QEvent, Qt
from PySide6.QtQuick import QQuickItem
from PySide6.QtQuickControls2 import QQuickStyle
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from utils.command_panel import CommandPanel, anchored_dock_rectangle, dock_rectangle, _restore_foreground_hwnd
from utils.qt_overlay import QtOverlay, overlay_rectangle, overlay_state, waveform_bar_levels
from utils.ui_state import TranscriptionUiSession, UiPhase

pytestmark = pytest.mark.core_headless


@pytest.fixture(scope="module")
def qt_app():
    QQuickStyle.setStyle("Basic")
    app = QApplication.instance() or QApplication(["overlay-tests"])
    app.setQuitOnLastWindowClosed(False)
    return app


@pytest.mark.parametrize("live", [False, True])
@pytest.mark.parametrize("bounds", [(0, 0, 1920, 1040), (-1280, -80, 1280, 720), (0, 0, 320, 220), (0, 0, 1, 1)])
def test_capsule_stays_on_selected_workarea(bounds, live):
    left, top, width, height = bounds
    x, y, w, h = overlay_rectangle(*bounds, live=live)
    assert left <= x <= x + w <= left + width
    assert top <= y <= y + h <= top + height
    if height >= 720:
        assert (y < top + height / 2) is live


def test_waveform_uses_pcm_and_silence_is_flat():
    assert waveform_bar_levels([0] * 36) == (0.,) * 18
    assert waveform_bar_levels([], fallback=0.) == (0.,) * 18
    assert waveform_bar_levels([0, 0, .25, .25, 1, 1], count=3) == (0., .5, 1.)
    assert waveform_bar_levels([float("nan")], count=3) == (0.,) * 3


@pytest.mark.parametrize("state,phase", [({"muted": True, "editing": True}, "muted"), ({"editing": True}, "paused"), ({"finishing": True}, "finishing")])
def test_persistent_pause_has_priority_over_recent_phrase(state, phase):
    snapshot = replace(TranscriptionUiSession().snapshot(), phase=UiPhase.PROCESSING, level_fraction=.8)
    result = overlay_state(snapshot, dict(active=True, mode="live", processing=True, **state), samples=[.8] * 100)
    assert result["phase"] == phase
    assert result["listening"] is False
    assert result["bars"] == [0.] * 18 and result["level"] == 0.
    assert result["processing"] is (phase == "finishing")


def test_live_phrase_processing_keeps_real_listening_visual():
    snapshot = replace(TranscriptionUiSession().snapshot(), phase=UiPhase.PROCESSING)
    result = overlay_state(snapshot, {"active": True, "mode": "live", "processing": True}, samples=[.25] * 36)
    assert result["phase"] == "recording"
    assert result["listening"] and not result["processing"]
    assert "still listening" in result["detail"]
    assert result["bars"] == [.5] * 18


def test_real_window_never_reads_muted_pcm_or_accepts_focus(qt_app, monkeypatch):
    from utils import config_paths
    monkeypatch.setitem(config_paths.settings, "overlay_enabled", False)
    status = {"active": True, "mode": "live", "muted": True}
    snapshot = replace(TranscriptionUiSession().snapshot(), phase=UiPhase.PROCESSING)
    reads = []
    overlay = QtOverlay(qt_app, snapshot_provider=lambda: snapshot,
                        dictation_status_provider=lambda: status,
                        waveform_provider=lambda: reads.append(True) or [.25] * 36)
    try:
        overlay.show()
        QTest.qWait(70)
        assert overlay.is_open()
        assert not reads
        assert overlay.model.state["phase"] == "muted"
        for flag in (Qt.WindowDoesNotAcceptFocus, Qt.WindowTransparentForInput, Qt.FramelessWindowHint):
            assert overlay.window.flags() & flag
        assert overlay.window.rootObject() is not None
        assert not overlay.window.grabWindow().isNull()
        status["muted"] = False
        overlay.refresh()
        assert reads and overlay.model.state["listening"]
        live_position = overlay.window.position()
        status["active"] = False
        overlay.set_processing("unsafe diagnostic must not become copy")
        assert overlay.window.position() == live_position
        assert "unsafe diagnostic" not in repr(overlay.model.state)
        status["active"] = True
        overlay.hide(delay_ms=40)
        overlay.show()
        QTest.qWait(65)
        assert overlay.is_open()
        overlay.hide()
        assert not overlay.is_open()
        assert not overlay._timer.isActive() and not overlay._close_timer.isActive()
        status.update(active=False, mode="hold")
        overlay.show()
        assert not overlay.is_open()
    finally:
        overlay.dispose()
        QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)
        qt_app.processEvents()


@pytest.mark.parametrize("bounds", [
    (0, 0, 2560, 1400),        # Display 1 primary (2560x1440 minus taskbar)
    (2560, 0, 1920, 1040),     # Display 2 secondary (1920x1080 minus taskbar)
    (2560, 0, 1280, 693),      # Display 2 at 150% DPI
    (-1920, 0, 1920, 1040),    # Negative-origin left monitor
    (0, 0, 320, 200),          # Tiny display
    (0, 0, 1, 1),              # Degenerate bounds
])
def test_agent_bar_stays_within_dual_monitor_workareas(bounds):
    left, top, width, height = bounds
    x, y, w, h = dock_rectangle(*bounds, preferred_width=688, preferred_height=84)
    assert left <= x <= x + w <= left + width
    assert top <= y <= y + h <= top + height


def test_agent_bar_focus_handoff_model_switch_and_non_activating_execution(qt_app):
    fixture = dict(
        number=7, assistant=True, enabled=True, key="f8", rect=None, visible=False,
        phase="idle", title="Ready", message="", steps=[], seconds=0,
        taskProvider="openai", taskModel="gpt-6.1-terra",
        taskModels=["gpt-6.1-terra", "gpt-6.2-sol", "gpt-6.3-astra"],
        openaiTasksReady=True, tasks=True, runningTask=False, step=0, maxSteps=24,
        handsFree=False, numbers=[], choices=[],
    )
    submitted = []
    switched = []
    cancelled = []

    def run_text(prompt):
        submitted.append((prompt, bool(panel.dock.flags() & Qt.WindowDoesNotAcceptFocus)))
        fixture.update(
            phase="checking", visible=True, runningTask=True, step=3, maxSteps=24,
            title="Task · Step 3 of 24", message="Inspecting your screens…",
        )
        return True

    def set_task_provider(provider, model=None, *, persist=False):
        switched.append((provider, model, persist))
        fixture["taskProvider"] = provider
        if model:
            fixture["taskModel"] = model

    commands = SimpleNamespace(
        snapshot=lambda: dict(fixture),
        approve=lambda _n: False,
        cancel=lambda: cancelled.append(True),
        listen=lambda: None,
        configure=lambda *_a: None,
        run_text=run_text,
        set_task_provider=set_task_provider,
        key="f8",
        task_detail="",
        heard="",
        agent_bar_toggle_seq=0,
    )
    panel = CommandPanel(commands)
    try:
        panel.refresh()
        QTest.qWait(60)
        root = panel.dock.rootObject()
        assert panel.dock.isVisible()
        assert panel.dock.flags() & Qt.WindowDoesNotAcceptFocus
        assert root.findChild(QQuickItem, "listenAssistant") is not None
        assert root.findChild(QQuickItem, "dockPromptInput") is not None
        assert root.findChild(QQuickItem, "dockModelPill") is not None

        # Summoning via hotkey sequence makes the bar focusable for typing.
        commands.agent_bar_toggle_seq = 1
        panel.refresh()
        QTest.qWait(40)
        assert not (panel.dock.flags() & Qt.WindowDoesNotAcceptFocus)
        assert getattr(commands, "dock_input_focused", False) is True

        # Switching model calls set_task_provider(..., persist=True).
        root.selectEngine.emit("openai", "gpt-6.3-astra")
        QTest.qWait(40)
        assert switched == [("openai", "gpt-6.3-astra", True)]
        assert root.property("activeEngineLabel") == "gpt-6.3-astra"

        # Submitting a prompt restores WindowDoesNotAcceptFocus BEFORE run_text runs.
        root.submitPrompt.emit("Open Calculator and compute 47 * 13")
        QTest.qWait(60)
        assert submitted == [("Open Calculator and compute 47 * 13", True)]
        assert panel.dock.flags() & Qt.WindowDoesNotAcceptFocus
        assert getattr(commands, "dock_input_focused", False) is False
        assert root.property("stepReadout") == "Step 3 of 24 · Inspecting your screens…"

        # While running a task, focus requests are rejected so execution stays non-activating.
        root.requestFocus.emit()
        QTest.qWait(30)
        assert panel.dock.flags() & Qt.WindowDoesNotAcceptFocus

        # Crisp text reply appears directly in the bar on result.
        commands.task_detail = "611"
        fixture.update(
            phase="result", visible=True, runningTask=False, step=0,
            title="Desktop task", message="OpenAI (gpt-6.3-astra) reports completion · 3 actions",
        )
        panel.refresh()
        QTest.qWait(40)
        assert root.property("hasResultBanner") is True
        assert root.property("replyPrimary") == "611"
        assert "gpt-6.3-astra" in root.property("replySecondary")
        fixture.update(visible=False)
        panel.refresh()
        assert not root.property("hasResultBanner")
    finally:
        panel.dispose()
        QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)
        qt_app.processEvents()


def test_dedicated_agent_bar_hotkey_toggle_keeps_dictation_separate():
    from utils.dictation_integration import DesktopDictationController
    from utils.hotkeys import create_global_listener

    suppressed = []
    edges = []
    listener = create_global_listener(
        on_press=lambda _k: None,
        on_release=lambda _k: None,
        command_edge=lambda name, down: edges.append((name, down)) or (name == "ctrl+space"),
        listener_factory=lambda **kw: SimpleNamespace(**kw, suppress_event=lambda: suppressed.append(True)),
        platform_name="win32",
    )
    hook = listener.win32_event_filter
    # Injected Ctrl+Space must be ignored.
    assert hook(256, SimpleNamespace(vkCode=0xA2, flags=0x10)) is False
    # Physical Left Ctrl down -> passes through to dictation recognizer.
    assert hook(256, SimpleNamespace(vkCode=0xA2, flags=0)) is True
    # Physical Space down while Ctrl held -> fires ctrl+space and suppresses Space.
    assert hook(256, SimpleNamespace(vkCode=0x20, flags=0)) is False
    # Space up -> also suppressed cleanly.
    assert hook(257, SimpleNamespace(vkCode=0x20, flags=0x80)) is False
    # Left Ctrl up -> passes through.
    assert hook(257, SimpleNamespace(vkCode=0xA2, flags=0x80)) is True
    assert edges == [("ctrl+space", True), ("ctrl+space", False)]
    assert len(suppressed) == 2

    # Controller integration: Ctrl+Space summons Agent Bar without triggering dictation.
    configured = []
    cmd = SimpleNamespace(
        lock=threading.RLock(),
        enabled=False,
        key="f8",
        planner="",
        decision=SimpleNamespace(enabled=False),
        assistant=SimpleNamespace(enabled=False, tasks=False),
        busy=lambda: False,
        cancel=lambda: False,
        configure=lambda en, act, rd, k: (configured.append((en, act, rd, k)), setattr(cmd, "enabled", en)),
        openai_tasks_ready=lambda: True,
        task_provider="",
        set_task_provider=lambda p, m=None: setattr(cmd, "task_provider", p),
    )
    host = SimpleNamespace(
        settings={"dictation_primary_key": "ctrl_r", "dictation_secondary_key": "ctrl_l", "agent_bar_hotkey": "ctrl+space"},
        client_enabled=True,
        recording=False,
        _hold_gesture_tentative=False,
        _transcription_state_lock=threading.RLock(),
        is_transcription_busy=lambda: False,
        commands=cmd,
        on_press=lambda k: setattr(host, "recording", True),
        cancel_active_transcription=lambda: setattr(host, "recording", False),
        _observe_pynput_press=lambda _k: None,
        _observe_pynput_release=lambda _k: None,
        _refresh_tray_menu=lambda: None,
        schedule_management_refresh=lambda: None,
        logger=SimpleNamespace(warning=lambda *_a: None, exception=lambda *_a: None),
    )
    controller = DesktopDictationController(host)
    controller.press("ctrl_r")
    assert controller.provisional and host.recording
    assert controller.command_edge("ctrl+space", True) is True
    assert controller.command_edge("ctrl+space", True) is True  # autorepeat absorbed
    assert controller.command_edge("ctrl+space", False) is True
    assert not controller.provisional and not host.recording
    assert cmd.enabled and cmd.assistant.enabled and cmd.assistant.tasks
    assert getattr(cmd, "agent_bar_toggle_seq", 0) == 1
    assert getattr(cmd, "agent_bar_toggle_seq", 0) == 1
    controller.release("ctrl_r")
    assert not controller._await_release and not controller.gestures.keys_down


def test_agent_bar_persistent_cards_copy_clear_and_voice_typing_handoff(qt_app):
    from PySide6.QtCore import QMetaObject
    from PySide6.QtGui import QGuiApplication

    fixture = dict(
        number=11, assistant=True, enabled=True, key="f8", rect=None, visible=False,
        phase="idle", title="Ready", message="", steps=[], seconds=0,
        taskProvider="openai", taskModel="gpt-6.1-terra",
        taskModels=["gpt-6.1-terra", "gpt-6.2-sol", "gpt-6.3-astra"],
        openaiTasksReady=True, tasks=True, runningTask=False, step=0, maxSteps=24,
        handsFree=False, numbers=[], choices=[],
        awaitingReply=False, pausedTask=False, replyKind="", persistentCard=False,
        hasConversation=False, conversationTurns=0,
    )
    card = dict(
        reply="", replyKind="", awaitingReply=False, pausedTask=False,
        persistentCard=False, hasConversation=False, turns=0,
    )
    events = []

    def clear_conversation():
        events.append("clear")
        card.update(reply="", replyKind="", awaitingReply=False, pausedTask=False,
                    persistentCard=False, hasConversation=False, turns=0)
        fixture.update(visible=False, phase="idle", message="", awaitingReply=False,
                       pausedTask=False, replyKind="", persistentCard=False,
                       hasConversation=False, conversationTurns=0)

    def start_listen():
        events.append("listen")
        fixture.update(phase="listening", visible=True, handsFree=True, message="Esc pauses")

    def cancel():
        events.append("cancel")
        fixture.update(phase="idle", visible=False, handsFree=False, message="")

    commands = SimpleNamespace(
        snapshot=lambda: dict(fixture),
        conversation_card=lambda: dict(card),
        clear_conversation=clear_conversation,
        approve=lambda _n: False,
        cancel=cancel,
        listen=start_listen,
        configure=lambda *_a: None,
        run_text=lambda text: events.append(("run", text)) or True,
        key="f8",
        task_detail="",
        heard="",
        agent_bar_toggle_seq=0,
    )
    panel = CommandPanel(commands)
    try:
        panel.refresh()
        QTest.qWait(40)
        root = panel.dock.rootObject()
        assert root.property("promptPlaceholder") == "Describe a task…"

        # 1. Persistent QUESTION card stays visible even when visible=False (no 10s auto-wipe).
        card.update(
            reply="Should I update Report_Q1.txt or Report_Q2.txt?",
            replyKind="question", awaitingReply=True, pausedTask=False,
            persistentCard=True, hasConversation=True, turns=1,
        )
        fixture.update(visible=False, phase="idle", awaitingReply=True, replyKind="question",
                       persistentCard=True, hasConversation=True, conversationTurns=1)
        panel.refresh()
        QTest.qWait(40)
        assert root.property("hasResultBanner") is True
        assert root.property("promptPlaceholder") == "Reply to CtrlSpeak…"
        assert root.property("cardBadgeLabel") == "QUESTION"

        # 2. Persistent PAUSED card switches placeholder to "Continue or steer…".
        card.update(
            reply="Paused after Step 3 of 24 on Chrome.",
            replyKind="paused", awaitingReply=False, pausedTask=True,
            persistentCard=True, hasConversation=True, turns=1,
        )
        fixture.update(awaitingReply=False, pausedTask=True, replyKind="paused")
        panel.refresh()
        QTest.qWait(40)
        assert root.property("promptPlaceholder") == "Continue or steer…"
        assert root.property("cardBadgeLabel") == "PAUSED"

        # 3. Long Screen Q&A REPLY card is scrollable, copies to clipboard, and dismisses via clearConversation().
        long_reply = "\n".join(f"Line {i}: Cloud Hosting budget detail and breakdown item." for i in range(1, 14))
        card.update(
            reply=long_reply, replyKind="reply", awaitingReply=False, pausedTask=False,
            persistentCard=True, hasConversation=True, turns=2,
        )
        fixture.update(pausedTask=False, replyKind="reply", conversationTurns=2)
        panel.refresh()
        QTest.qWait(50)
        assert root.property("promptPlaceholder") == "Ask a follow-up…"
        scroll = root.findChild(QQuickItem, "dockReplyScroll")
        assert scroll is not None and scroll.property("contentHeight") > scroll.property("height")
        assert root.property("preferredHeight") <= 300

        def set_reading(active):
            events.append(("voice", active))
            fixture["readingReply"] = active
            commands.speaker.active = active
        commands.speaker = SimpleNamespace(active=False, stop=lambda: set_reading(False))
        commands.read_reply = lambda: set_reading(True)
        read_btn = root.findChild(QQuickItem, "dockReadReplyButton")
        assert read_btn is not None and read_btn.isVisible()
        assert QMetaObject.invokeMethod(read_btn, "click")
        assert read_btn.property("text") == "Stop"
        assert "Mic paused" in root.property("replySecondary")
        assert QMetaObject.invokeMethod(read_btn, "click")
        assert events[-2:] == [("voice", True), ("voice", False)]
        assert read_btn.property("text") == "Read"

        copy_btn = root.findChild(QQuickItem, "dockCopyReplyButton")
        assert copy_btn is not None and QMetaObject.invokeMethod(copy_btn, "click")
        QTest.qWait(30)
        assert QGuiApplication.clipboard().text() == long_reply
        assert root.property("copiedFeedback") is True

        # Browsing never runs an old prompt, triggers speech or changes the pending turn.
        before = list(events)
        card["earlierReplies"] = ["Earlier <b>plain text</b>", "Oldest response"]
        panel.refresh()
        QTest.qWait(30)
        def navigate(name):
            item = root.findChild(QQuickItem, "dock" + name + "Reply")
            assert item.isVisible() and item.isEnabled() and QMetaObject.invokeMethod(item, "click")
            QTest.qWait(25)
        navigate("Earlier")
        assert root.property("browsing") and not read_btn.isVisible()
        assert root.property("replyPrimary") == card["earlierReplies"][0]
        assert QMetaObject.invokeMethod(copy_btn, "click")
        assert QGuiApplication.clipboard().text() == card["earlierReplies"][0]
        navigate("Earlier")
        assert root.property("replyPrimary") == card["earlierReplies"][1]
        assert not root.findChild(QQuickItem, "dockEarlierReply").isEnabled()
        navigate("Newer")
        navigate("Latest")
        assert root.property("replyPrimary") == long_reply and read_btn.isVisible()
        navigate("Earlier")
        fixture["number"] += 1
        panel.refresh()
        assert root.property("replyPrimary") == long_reply and not root.property("browsing")
        assert events == before
        prompt = root.findChild(QQuickItem, "dockPromptInput")
        prompt.forceActiveFocus()
        QTest.keyClick(panel.dock, Qt.Key.Key_Up, Qt.KeyboardModifier.AltModifier)
        assert root.property("replyPrimary") == card["earlierReplies"][0]
        QTest.keyClick(panel.dock, Qt.Key.Key_Down, Qt.KeyboardModifier.AltModifier)
        assert root.property("replyPrimary") == long_reply
        QTest.keyClick(panel.dock, Qt.Key.Key_Up, Qt.KeyboardModifier.AltModifier)
        QTest.keyClick(panel.dock, Qt.Key.Key_A)
        assert prompt.property("text") == "a" and root.property("replyPrimary") == long_reply
        prompt.setProperty("text", "")
        card.pop("earlierReplies")

        # Guide buttons send navigation requests, never simulated desktop input.
        commands.guide_action = lambda action: events.append(("guide", action))
        card.update(reply="Choose the display.", replyKind="guide")
        fixture.update(guideActive=True, guideStep=2, guideCount=2, replyKind="guide")
        panel.refresh()
        QTest.qWait(25)
        assert root.property("guiding") and root.property("cardBadgeLabel") == "GUIDE  ·  STEP 2"
        for suffix, action in (("Back", "back"), ("Check", "check"), ("Next", "next"), ("End", "end")):
            item = root.findChild(QQuickItem, f"dockGuide{suffix}Button")
            assert item.isVisible() and item.isEnabled()
            assert QMetaObject.invokeMethod(item, "click")
            assert events[-1] == ("guide", action)
        fixture.update(guideActive=False, askOnly=True, tasks=True)
        commands.set_ask_only = lambda enabled: (events.append(("ask", enabled)), fixture.update(askOnly=enabled), True)[2]
        card.update(reply="Two inputs are connected.", replyKind="reply")
        panel.refresh()
        QTest.qWait(50)
        assert root.property("cardBadgeLabel") == "ASK ONLY"
        ask = root.findChild(QQuickItem, "dockAskOnlyButton")
        assert ask.isVisible() and ask.property("text") == "End Ask"
        prompt = root.findChild(QQuickItem, "dockPromptInput")
        prompt.setProperty("text", "Click number three")
        assert QMetaObject.invokeMethod(ask, "click")
        assert events[-1] == ("ask", False) and prompt.property("text") == ""
        assert not root.property("askOnly")
        card.update(reply=long_reply, replyKind="reply")
        panel.refresh()

        dismiss_btn = root.findChild(QQuickItem, "dockDismissCardButton")
        assert dismiss_btn is not None and QMetaObject.invokeMethod(dismiss_btn, "click")
        QTest.qWait(30)
        assert "clear" in events
        assert root.property("hasResultBanner") is False
        assert root.property("promptPlaceholder") == "Describe a task…"

        # 4. Enter on empty bar starts listening and drops dock focus cleanly.
        panel._set_dock_focusable(True)
        QTest.qWait(30)
        assert not (panel.dock.flags() & Qt.WindowDoesNotAcceptFocus)
        QMetaObject.invokeMethod(root, "triggerSubmit")
        QTest.qWait(40)
        assert "listen" in events
        assert panel.dock.flags() & Qt.WindowDoesNotAcceptFocus
        assert root.property("hearing") is True

        # 5. Type-to-override-mic while listening stops mic, focuses bar, and seeds typed text.
        root.overrideListening.emit("open notepad")
        QTest.qWait(40)
        assert "cancel" in events
        assert not (panel.dock.flags() & Qt.WindowDoesNotAcceptFocus)
        prompt_field = root.findChild(QQuickItem, "dockPromptInput")
        assert prompt_field.property("text") == "open notepad"
    finally:
        panel.dispose()
        QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)
        qt_app.processEvents()


def test_persistent_card_survives_idle_clicks_and_typing_but_still_cancels_on_esc_or_busy():
    from utils.dictation_integration import DesktopDictationController

    cancels = []
    mouse_calls = []
    state = {"busy": False, "persistent": True}
    cmd = SimpleNamespace(
        enabled=True,
        request=None,
        busy=lambda: state["busy"],
        cancel=lambda: cancels.append(True),
        mouse=lambda x, y, left: mouse_calls.append((x, y, left)),
        conversation_card=lambda: {"persistentCard": state["persistent"]},
    )
    host = SimpleNamespace(
        settings={"dictation_primary_key": "ctrl_r", "dictation_secondary_key": "ctrl_l"},
        client_enabled=True,
        recording=False,
        _hold_gesture_tentative=False,
        is_transcription_busy=lambda: False,
        commands=cmd,
        _observe_pynput_press=lambda _k: None,
        _observe_pynput_release=lambda _k: None,
        logger=SimpleNamespace(warning=lambda *_a: None, exception=lambda *_a: None),
    )
    controller = DesktopDictationController(host)

    # Idle + persistent card: ordinary typing, clicking, and scrolling in other apps do NOT auto-wipe it.
    controller.press("a")
    controller.release("a")
    controller._click(100, 100, SimpleNamespace(name="left"), True)
    controller._scroll(100, 100, 0, -1)
    assert not cancels and not mouse_calls

    # Esc still cancels/dismisses cleanly.
    controller.press("esc")
    controller.release("esc")
    assert len(cancels) == 1

    # When a task IS busy, any key, click, or scroll cancels immediately.
    state["busy"] = True
    controller.press("a")
    controller.release("a")
    controller._click(100, 100, SimpleNamespace(name="left"), True)
    controller._scroll(100, 100, 0, -1)
    assert len(cancels) == 3 and len(mouse_calls) == 1


@pytest.mark.parametrize("bounds,anchor,bottom", [
    ((0, 0, 2560, 1400), (-100, -50), False),         # Clamped to Display 1 top-left
    ((0, 0, 2560, 1400), (2400, 1500), True),          # Clamped to Display 1 bottom-right
    ((2560, 0, 1920, 1040), (2500, 1200), False),      # Clamped inside Display 2 (never into dead zone y>=1080)
    ((2560, 0, 1920, 1040), (4300, 960), True),        # Clamped to Display 2 lower-right
])
def test_anchored_dock_rectangle_clamps_drag_positions_inside_dual_monitors(bounds, anchor, bottom):
    left, top, width, height = bounds
    x, y, w, h = anchored_dock_rectangle(
        left, top, width, height, 688, 120, anchor[0], anchor[1], anchor_bottom=bottom,
    )
    assert left <= x <= x + w <= left + width
    assert top <= y <= y + h <= top + height


def test_agent_bar_drag_anchor_persists_across_refresh_and_resets(qt_app):
    fixture = dict(
        number=15, assistant=True, enabled=True, key="f8", rect=None, visible=False,
        phase="idle", title="Ready", message="", steps=[], seconds=0,
        taskProvider="openai", taskModel="gpt-6.1-terra",
        taskModels=["gpt-6.1-terra", "gpt-6.2-sol", "gpt-6.3-astra"],
        openaiTasksReady=True, tasks=True, runningTask=False, step=0, maxSteps=30,
        handsFree=False, numbers=[], choices=[],
    )
    commands = SimpleNamespace(
        snapshot=lambda: dict(fixture), approve=lambda _n: False, cancel=lambda: None,
        listen=lambda: None, configure=lambda *_a: None, key="f8", task_detail="", heard="",
    )
    panel = CommandPanel(commands)
    try:
        panel.refresh()
        QTest.qWait(40)
        root = panel.dock.rootObject()
        assert root.findChild(QQuickItem, "dockDragHandle") is not None
        default_pos = (panel.dock.x(), panel.dock.y())

        # Drag to a custom top-left anchor and verify it persists across refresh & hide/show.
        panel.drag_dock_to(40, 28)
        assert panel._dock_anchor is not None
        dragged_pos = (panel.dock.x(), panel.dock.y())
        assert dragged_pos[1] < default_pos[1] or dragged_pos[0] != default_pos[0]

        fixture.update(phase="aiming", visible=True)
        panel.refresh()
        assert not panel.dock.isVisible()
        fixture.update(phase="idle", visible=False)
        panel.refresh()
        assert panel.dock.isVisible()
        assert (panel.dock.x(), panel.dock.y()) == dragged_pos

        # Double-clicking the drag handle emits resetAnchor and restores default placement.
        root.resetAnchor.emit()
        QTest.qWait(30)
        assert panel._dock_anchor is None
        assert (panel.dock.x(), panel.dock.y()) == default_pos
    finally:
        panel.dispose()
        QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)
        qt_app.processEvents()


def test_restore_foreground_hwnd_falls_back_to_force_foreground(monkeypatch):
    import utils.command_panel as panel_mod
    import utils.desktop_windows as dw_mod

    if panel_mod.sys.platform != "win32":
        monkeypatch.setattr(panel_mod.sys, "platform", "win32")

    state = {"fg": 111, "forced": []}

    class FakeUser32:
        def IsWindow(self, hwnd):
            return int(hwnd.value if hasattr(hwnd, "value") else hwnd) == 222

        def IsWindowVisible(self, hwnd):
            return True

        def GetForegroundWindow(self):
            return state["fg"]

        def SetForegroundWindow(self, hwnd):
            return False  # Simulate Windows 10 foreground lock blocking bare SetForegroundWindow

    fake_user32 = FakeUser32()
    monkeypatch.setattr(panel_mod.ctypes, "windll", SimpleNamespace(user32=fake_user32), raising=False)

    def fake_force(u, hwnd):
        assert u is fake_user32
        val = int(hwnd.value if hasattr(hwnd, "value") else hwnd)
        state["forced"].append(val)
        state["fg"] = val

    monkeypatch.setattr(dw_mod, "_force_foreground", fake_force)
    assert _restore_foreground_hwnd(222) is True
    assert state["forced"] == [222]
    assert _restore_foreground_hwnd(999) is False


def test_capture_foreground_hwnd_excludes_ctrlspeak_and_shell_falls_back_to_top_user_window():
    import utils.command_panel as panel_mod

    own_pid = 4242
    # Mock window table: hwnd -> (pid, cls, visible, iconic, exstyle, title, cloaked, rect)
    windows = {
        10: (own_pid, "Qt6QWindowIcon", True, False, 0, "CtrlSpeak", False, (0, 0, 700, 80)),
        20: (900, "Shell_TrayWnd", True, False, 0, "Taskbar", False, (0, 1400, 2560, 1440)),
        21: (900, "Shell_SecondaryTrayWnd", True, False, 0, "", False, (2560, 1040, 4480, 1080)),
        22: (900, "Progman", True, False, 0, "Program Manager", False, (0, 0, 2560, 1440)),
        23: (900, "WorkerW", True, False, 0, "", False, (0, 0, 2560, 1440)),
        30: (1500, "ToolClass", True, False, panel_mod._WS_EX_TOOLWINDOW, "Floating Tool", False, (10, 10, 200, 100)),
        31: (1501, "ApplicationFrameWindow", True, False, 0, "Settings", True, (0, 0, 800, 600)),  # cloaked UWP
        32: (1502, "Notepad", True, True, 0, "Minimized.txt", False, (0, 0, 600, 400)),  # iconic
        33: (1503, "HelperClass", True, False, 0, "", False, (0, 0, 100, 100)),  # empty title
        40: (2000, "Chrome_WidgetWin_1", True, False, 0, "YouTube - Google Chrome", False, (2560, 0, 4480, 1040)),
    }
    state = {"fg": 10}

    def _raw(h):
        return int(h.value if hasattr(h, "value") else h)

    class FakeUser32:
        def GetForegroundWindow(self):
            return state["fg"]

        def IsWindow(self, h):
            return _raw(h) in windows

        def IsWindowVisible(self, h):
            return windows[_raw(h)][2]

        def IsIconic(self, h):
            return windows[_raw(h)][3]

        def GetWindowThreadProcessId(self, h, pid_ptr):
            pid_ptr._obj.value = windows[_raw(h)][0]
            return 1

        def GetClassNameW(self, h, buf, _n):
            cls = windows[_raw(h)][1]
            buf.value = cls
            return len(cls)

        def GetWindowLongW(self, h, _idx):
            return windows[_raw(h)][4]

        def GetWindowTextLengthW(self, h):
            return len(windows[_raw(h)][5])

        def GetWindowRect(self, h, rect_ptr):
            l, t, r, b = windows[_raw(h)][7]
            rect_ptr._obj.left, rect_ptr._obj.top, rect_ptr._obj.right, rect_ptr._obj.bottom = l, t, r, b
            return 1

    class FakeDwm:
        def DwmGetWindowAttribute(self, h, _attr, flag_ptr, _size):
            flag_ptr._obj.value = 1 if windows[_raw(h)][6] else 0
            return 0

    z_order = [10, 20, 21, 22, 23, 30, 31, 32, 33, 40]
    u, d = FakeUser32(), FakeDwm()

    # Foreground = CtrlSpeak's own PID -> falls back to topmost visible non-tool external window (Chrome=40).
    assert panel_mod._capture_foreground_hwnd(own_pid=own_pid, user32=u, dwmapi=d, top_level_hwnds=z_order) == 40
    # Foreground = taskbar / desktop shell classes -> falls back to Chrome=40.
    for shell_hwnd in (20, 21, 22, 23):
        state["fg"] = shell_hwnd
        assert panel_mod._capture_foreground_hwnd(own_pid=own_pid, user32=u, dwmapi=d, top_level_hwnds=z_order) == 40
    # Foreground = external Chrome window directly -> returned without fallback.
    state["fg"] = 40
    assert panel_mod._capture_foreground_hwnd(own_pid=own_pid, user32=u, dwmapi=d, top_level_hwnds=z_order) == 40
    # Excluded HWND skipped cleanly.
    assert panel_mod._capture_foreground_hwnd(exclude_hwnd=40, own_pid=own_pid, user32=u, dwmapi=d, top_level_hwnds=z_order) == 0


def test_set_dock_focusable_reapplies_capture_exclusion_after_show_and_restores_fallback(qt_app, monkeypatch):
    import utils.command_panel as panel_mod

    fixture = dict(
        number=20, assistant=True, enabled=True, key="f8", rect=None, visible=False,
        phase="idle", title="Ready", message="", steps=[], seconds=0,
        taskProvider="openai", taskModel="gpt-6.1-terra",
        taskModels=["gpt-6.1-terra", "gpt-6.2-sol", "gpt-6.3-astra"],
        openaiTasksReady=True, tasks=True, runningTask=False, step=0, maxSteps=30,
        handsFree=False, numbers=[], choices=[],
    )
    commands = SimpleNamespace(
        snapshot=lambda: dict(fixture), approve=lambda _n: False, cancel=lambda: None,
        listen=lambda: None, configure=lambda *_a: None, key="f8", task_detail="", heard="",
    )
    events = []
    panel = CommandPanel(commands)
    try:
        panel.refresh()
        QTest.qWait(30)
        orig_show = panel.dock.show

        def tracked_show():
            events.append("show")
            return orig_show()

        monkeypatch.setattr(panel.dock, "show", tracked_show)
        monkeypatch.setattr(panel_mod, "_exclude_from_capture", lambda win: events.append("exclude") or True)
        # Simulate initially failing to capture prev_hwnd (0), then finding Chrome (404) on restore fallback.
        captures = iter([0, 404])
        restored = []
        monkeypatch.setattr(panel_mod, "_capture_foreground_hwnd", lambda _ex=0: next(captures, 0))
        monkeypatch.setattr(panel_mod, "_restore_foreground_hwnd", lambda hwnd: restored.append(hwnd) or True)

        panel._set_dock_focusable(True)
        # Ensure "exclude" ran AFTER "show" following setFlags(focusable=True).
        last_show = max(i for i, e in enumerate(events) if e == "show")
        assert "exclude" in events[last_show + 1:]

        events.clear()
        panel._set_dock_focusable(False, restore_prev=True)
        last_show_off = max(i for i, e in enumerate(events) if e == "show")
        assert "exclude" in events[last_show_off + 1:]
        assert restored == [404]
    finally:
        panel.dispose()
        QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)
        qt_app.processEvents()


def test_project_annotations_to_screens_handles_mixed_dpi_dual_monitors():
    from PySide6.QtCore import QRect
    from utils.command_panel import project_annotations_to_screens

    class FakeScreen:
        def __init__(self, name, geom, dpr):
            self._name = name
            self._geom = geom
            self._dpr = dpr

        def name(self):
            return self._name

        def geometry(self):
            return self._geom

        def devicePixelRatio(self):
            return self._dpr

    # Display 1: 2560x1440 physical at 125% DPI (2048x1152 logical)
    # Display 2: 1920x1080 physical at 100% DPI (1920x1080 logical) at x=2560
    d1 = FakeScreen("DISPLAY1", QRect(0, 0, 2048, 1152), 1.25)
    d2 = FakeScreen("DISPLAY2", QRect(2560, 0, 1920, 1080), 1.0)
    phys = [
        ("DISPLAY1", 0, 0, 2560, 1440),
        ("DISPLAY2", 2560, 0, 1920, 1080),
    ]
    marks = [
        {
            "id": "m1", "kind": "box", "screen": 1,
            "rect": [1280, 720, 250, 100], "start": None, "end": None,
            "labelRect": [1280, 660, 200, 40], "text": "Primary action",
            "color": "aurora", "placement": "above", "arrow": False, "curved": False,
        },
        {
            "id": "m2", "kind": "callout", "screen": 2,
            "rect": None, "start": [3600, 700], "end": [3875, 878],
            "labelRect": [3460, 650, 220, 42], "text": "Fullscreen button",
            "color": "cyan", "placement": "above", "arrow": True, "curved": True,
        },
    ]
    grouped = project_annotations_to_screens(marks, [d1, d2], physical_monitors=phys)
    assert set(grouped.keys()) == {d1, d2}
    # D1 125% DPI: (1280, 720) -> (1024.0, 576.0), (250, 100) -> (200.0, 80.0)
    assert grouped[d1][0]["rect"] == [1024.0, 576.0, 200.0, 80.0]
    assert grouped[d1][0]["labelRect"] == [1024.0, 528.0, 160.0, 32.0]
    # D2 100% DPI: (3875, 878) -> screen-local (1315.0, 878.0)
    assert grouped[d2][0]["end"] == [1315.0, 878.0]
    assert grouped[d2][0]["start"] == [1040.0, 700.0]
    assert grouped[d2][0]["labelRect"] == [900.0, 650.0, 220.0, 42.0]


def test_command_panel_annotations_overlay_renders_pixels_and_dock_clear_marks(qt_app, monkeypatch):
    from PySide6.QtCore import QMetaObject, qInstallMessageHandler
    from PySide6.QtGui import QGuiApplication
    import utils.command_panel as panel_mod

    screen = QGuiApplication.primaryScreen()
    geom = screen.geometry()
    dpr = float(screen.devicePixelRatio() or 1.0)
    ox, oy = geom.x(), geom.y()

    sample_marks = [
        {
            "id": "b1", "kind": "box", "screen": 1,
            "rect": [ox + round(120 * dpr), oy + round(120 * dpr), round(220 * dpr), round(84 * dpr)],
            "start": None, "end": None,
            "labelRect": [ox + round(120 * dpr), oy + round(66 * dpr), round(210 * dpr), round(38 * dpr)],
            "text": "Highlighted target region",
            "color": "aurora", "placement": "above", "arrow": False, "curved": False,
        },
        {
            "id": "a1", "kind": "arrow", "screen": 1,
            "rect": None,
            "start": [ox + round(440 * dpr), oy + round(240 * dpr)],
            "end": [ox + round(340 * dpr), oy + round(162 * dpr)],
            "labelRect": [ox + round(430 * dpr), oy + round(246 * dpr), round(180 * dpr), round(38 * dpr)],
            "text": "Direct arrow pointer",
            "color": "amber", "placement": "below", "arrow": True, "curved": True,
        },
        {
            "id": "c1", "kind": "callout", "screen": 1,
            "rect": None,
            "start": [ox + round(200 * dpr), oy + round(360 * dpr)],
            "end": [ox + round(260 * dpr), oy + round(430 * dpr)],
            "labelRect": [ox + round(90 * dpr), oy + round(312 * dpr), round(230 * dpr), round(40 * dpr)],
            "text": "Click here to continue",
            "color": "green", "placement": "above", "arrow": True, "curved": False,
        },
    ]

    fixture = dict(
        number=30, assistant=True, enabled=True, key="f8", rect=None, visible=False,
        phase="idle", title="Ready", message="", steps=[], seconds=0,
        taskProvider="openai", taskModel="gpt-6.1-terra",
        taskModels=["gpt-6.1-terra", "gpt-6.2-sol", "gpt-6.3-astra"],
        openaiTasksReady=True, tasks=True, runningTask=False, step=0, maxSteps=24,
        handsFree=False, numbers=[], choices=[], annotations=[],
    )
    cleared = []

    def clear_annotations():
        cleared.append(True)
        fixture["annotations"] = []

    commands = SimpleNamespace(
        snapshot=lambda: dict(fixture), approve=lambda _n: False, cancel=lambda: None,
        listen=lambda: None, configure=lambda *_a: None, clear_annotations=clear_annotations,
        key="f8", task_detail="", heard="",
    )

    qml_errors = []
    prev_handler = qInstallMessageHandler(
        lambda _kind, _ctx, msg: qml_errors.append(str(msg))
        if (".qml:" in str(msg) or "Binding loop" in str(msg)) else None
    )
    win32_calls = []
    monkeypatch.setattr(panel_mod, "_ensure_click_through", lambda w: win32_calls.append("click_through") or True)
    monkeypatch.setattr(panel_mod, "_exclude_from_capture", lambda w: win32_calls.append("exclude") or True)
    monkeypatch.delenv("CTRLSPEAK_TEST_CAPTURE_ANNOTATIONS", raising=False)

    panel = CommandPanel(commands)
    try:
        panel.refresh()
        QTest.qWait(40)
        dock_root = panel.dock.rootObject()
        clear_btn = dock_root.findChild(QQuickItem, "dockClearAnnotationsButton")
        assert clear_btn is not None and not clear_btn.isVisible()
        assert not panel.annotations

        # Show annotations -> creates passive per-screen overlay, enforces click-through + capture exclusion.
        fixture["annotations"] = sample_marks
        panel.refresh()
        QTest.qWait(120)
        assert len(panel.annotations) == 1
        overlay = next(iter(panel.annotations.values()))
        assert overlay.isVisible()
        assert overlay.flags() & Qt.WindowTransparentForInput
        assert overlay.flags() & Qt.WindowDoesNotAcceptFocus
        assert "click_through" in win32_calls and "exclude" in win32_calls
        assert clear_btn.isVisible()

        # Verify non-empty rendered pixels via grab_annotations().
        frames = panel.grab_annotations()
        assert len(frames) == 1
        img = next(iter(frames.values()))
        assert not img.isNull() and img.width() > 0 and img.height() > 0
        raw = bytes(img.constBits())
        assert any(b != 0 for b in raw), "Annotation overlay rendered completely blank"

        # Test CTRLSPEAK_TEST_CAPTURE_ANNOTATIONS=1 skips WDA_EXCLUDEFROMCAPTURE even on fresh overlay creation.
        panel._annotations([])
        win32_calls.clear()
        monkeypatch.setenv("CTRLSPEAK_TEST_CAPTURE_ANNOTATIONS", "1")
        panel._annotations(sample_marks)
        assert "click_through" in win32_calls
        assert "exclude" not in win32_calls

        # Clicking "Clear marks" in AssistantDock clears annotations and hides overlay.
        assert QMetaObject.invokeMethod(clear_btn, "click")
        QTest.qWait(60)
        assert cleared == [True]
        assert not panel.annotations
        assert not clear_btn.isVisible()
        assert not qml_errors, qml_errors
    finally:
        panel.dispose()
        QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)
        qt_app.processEvents()
        qInstallMessageHandler(prev_handler)


def test_agent_bar_batch_narration_uipi_notice_and_speculative_prefetch(qt_app):
    from PySide6.QtCore import qInstallMessageHandler

    fixture = dict(
        number=40, assistant=True, enabled=True, key="f8", rect=None, visible=False,
        phase="idle", title="Ready", message="", steps=[], seconds=0,
        taskProvider="openai", taskModel="gpt-6.1-terra",
        taskModels=["gpt-6.1-terra", "gpt-6.2-sol", "gpt-6.3-astra"],
        openaiTasksReady=True, tasks=True, runningTask=False, step=0, maxSteps=24,
        handsFree=False, numbers=[], choices=[], annotations=[],
        batchStep=0, batchTotal=0, batchLabel="", elevatedNotice="",
    )
    prefetches = []
    commands = SimpleNamespace(
        snapshot=lambda: dict(fixture), approve=lambda _n: False, cancel=lambda: None,
        listen=lambda: None, configure=lambda *_a: None,
        prepare_capture=lambda: prefetches.append(True),
        key="f8", task_detail="", heard="",
    )
    qml_errors = []
    prev_handler = qInstallMessageHandler(
        lambda _kind, _ctx, msg: qml_errors.append(str(msg))
        if (".qml:" in str(msg) or "Binding loop" in str(msg)) else None
    )
    panel = CommandPanel(commands)
    try:
        panel.refresh()
        QTest.qWait(40)
        dock_root = panel.dock.rootObject()
        status_label = dock_root.findChild(QQuickItem, "dockStatusLabel")
        uipi_card = dock_root.findChild(QQuickItem, "dockElevatedNoticeCard")
        uipi_text = dock_root.findChild(QQuickItem, "dockElevatedNoticeText")
        assert status_label is not None and uipi_card is not None and uipi_text is not None
        assert not uipi_card.isVisible()

        # 1. Opening Agent Bar triggers speculative Turn-1 capture; closing does not.
        assert panel.toggle_agent_bar() is True
        assert len(prefetches) == 1
        assert panel.toggle_agent_bar() is True  # closes focus
        assert len(prefetches) == 1
        # Clicking input also triggers speculative prefetch when unfocused.
        dock_root.requestFocus.emit()
        QTest.qWait(30)
        assert len(prefetches) == 2

        # 2. Live multi-action batch readout shows concise "Step N · Action k/m · <label>…".
        fixture.update(
            phase="running", visible=True, runningTask=True, step=2, maxSteps=24,
            title="Task", message="Running batch",
            batchStep=2, batchTotal=3, batchLabel="Typing",
        )
        panel.refresh()
        QTest.qWait(40)
        assert status_label.property("text") == "Step 2 · Action 2/3 · Typing…"

        # Single-step fallback when batchTotal <= 1 restores normal step readout.
        fixture.update(batchStep=0, batchTotal=0, batchLabel="", message="Inspecting your screens…")
        panel.refresh()
        QTest.qWait(30)
        assert status_label.property("text") == "Step 2 of 24 · Inspecting your screens…"

        # A real task supplies the current stage. Keep raw prompts out of the
        # status row and retain the original request across mouse-down/up.
        from PySide6.QtCore import QPointF
        from unittest.mock import patch
        pauses = []
        commands.pause_from_bar = pauses.append
        commands.heard = "Sensitive draft should not be repeated"
        fixture.update(phase="checking", runningTask=True, taskPhase="plan", message="Choosing the next action",
                       canSteer=True, taskSeconds=3, reducedMotion=True)
        panel.refresh()
        QTest.qWait(60)
        row = dock_root.findChild(QQuickItem, "dockTaskPhases")
        stop = dock_root.findChild(QQuickItem, "dockStopButton")
        assert row.isVisible() and stop.property("text") == "Pause · Esc"
        assert dock_root.property("taskTime") == "3s"
        assert not dock_root.findChild(QQuickItem, "dockHeardLabel").property("text")
        assert status_label.property("text") == "Choosing the next action"
        with patch.object(panel, "_reposition_dock", side_effect=AssertionError("Timer moved the bar")):
            fixture.update(taskSeconds=66)
            panel.refresh()
            assert dock_root.property("taskTime") == "1m 6s"
        pt = stop.mapToScene(QPointF(stop.width()/2, stop.height()/2)).toPoint()
        QTest.mousePress(panel.dock, Qt.LeftButton, Qt.NoModifier, pt)
        assert stop.property("pressedRequest") == 40
        fixture.update(number=41)
        panel.refresh()
        QTest.mouseRelease(panel.dock, Qt.LeftButton, Qt.NoModifier, pt)
        assert pauses == [40]
        fixture.update(taskPhase="act", phase="aiming", message="Clicking · Display 2",
                       batchStep=1, batchTotal=3)
        panel.refresh()
        QTest.qWait(30)
        assert dock_root.property("taskPosition") == "Step 2 · Action 1/3"
        assert status_label.property("text") == "Clicking · Display 2"
        fixture.update(phase="checking", taskPhase="plan", askOnly=True, canSteer=False,
                       batchStep=0, batchTotal=0, message="Preparing an answer")
        panel.refresh()
        assert stop.property("text") == "Stop · Esc"
        assert dock_root.property("taskPosition") == "Ask only · No input"
        fixture.update(askOnly=False, taskPhase="", taskSeconds=0)
        commands.heard = ""

        # 3. Elevated / Admin (UIPI) guidance pill appears cleanly and hides when cleared.
        notice = "Task Manager is running as Administrator — click it yourself to continue."
        fixture.update(phase="idle", visible=False, runningTask=False, step=0, elevatedNotice=notice)
        panel.refresh()
        QTest.qWait(40)
        assert uipi_card.isVisible()
        assert uipi_text.property("text") == notice

        fixture.update(elevatedNotice="")
        panel.refresh()
        QTest.qWait(30)
        assert not uipi_card.isVisible()
        assert not qml_errors, qml_errors
    finally:
        panel.dispose()
        QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)
        qt_app.processEvents()
        qInstallMessageHandler(prev_handler)


def test_callout_reflow_uses_logical_metrics_and_keeps_the_dock_out_of_the_way(qt_app):
    from utils import annotations as ann
    from utils.command_panel import avoid_marks, layout_annotation_labels
    raw = [dict(kind="callout", targetRect=[560 + i * 50, 610, 40, 24], labelRect=[560, 540, 72, 16],
                text=f"{i+1} · Select the desired display and open the resolution selector.", arrow=True,
                placement="above") for i in range(5)]
    laid_out = layout_annotation_labels(raw, 1280, 720)
    for i, mark in enumerate(laid_out):
        x, y, w, h = mark["labelRect"]
        assert 8 <= x and 8 <= y and x + w <= 1272 and y + h <= 712 and h >= 48
        assert mark["start"] and mark["end"] and mark["labelRect"] != raw[i]["labelRect"]
        assert not any(ann._rects_overlap(mark["labelRect"], m["labelRect"], pad=0)
                       for m in laid_out[:i])
        assert not any(ann._rects_overlap(mark["labelRect"], m["targetRect"], pad=0)
                       for m in laid_out)
    old = (296, 568, 688, 136)
    area = (0, 0, 1280, 720)
    blocks = [box for m in laid_out for box in (m["targetRect"], m["labelRect"])]
    moved = avoid_marks(old, area, blocks)
    assert moved != old and not any(ann._rects_overlap(moved, box) for box in blocks)
    assert avoid_marks(old, area, []) == old


def test_monitor_projection_never_reassigns_an_unplugged_monitor_or_dead_zone(qt_app):
    from utils.command_panel import project_annotations_to_screens
    from PySide6.QtGui import QGuiApplication
    primary = QGuiApplication.primaryScreen()
    screens = [primary]
    physical = [(primary.name(), 0, 0, 2560, 1440)]
    mark = dict(kind="box", rect=[3300, 120, 150, 40], screen=1, labelRect=[2300, 50, 120, 25])
    assert not project_annotations_to_screens([mark], screens, physical_monitors=physical)
    arrow = dict(kind="arrow", targetRect=[2600, 45, 52, 28], end=[2559, 56], start=[2580, 44])
    assert not project_annotations_to_screens([arrow], screens, physical_monitors=physical)


def test_agent_bar_routing_quick_switcher_and_fallback_chip(qt_app):
    from PySide6.QtCore import QMetaObject, qInstallMessageHandler

    routes = [
        {"id": "openai_sub", "shortLabel": "Codex", "enabled": True, "paid": False, "paidOptIn": False, "status": "ready"},
        {"id": "antigravity_sub", "shortLabel": "Antigravity", "enabled": True, "paid": False, "paidOptIn": False, "status": "ready"},
        {"id": "gemini_free", "shortLabel": "Gemini Free", "enabled": True, "paid": False, "paidOptIn": False, "status": "rate_limited"},
        {"id": "gemini_paid", "shortLabel": "Gemini Paid", "enabled": False, "paid": True, "paidOptIn": False, "status": "disabled"},
        {"id": "openai_paid", "shortLabel": "OpenAI Paid", "enabled": False, "paid": True, "paidOptIn": False, "status": "disabled"},
    ]
    fixture = dict(
        number=60, assistant=True, enabled=True, key="f8", rect=None, visible=False,
        phase="idle", title="Ready", message="", steps=[], seconds=0,
        taskProvider="", taskModel="gpt-6.1-terra",
        taskModels=["gpt-6.1-terra", "gpt-6.2-sol", "gpt-6.3-astra"],
        openaiTasksReady=False, tasks=True, runningTask=False, step=0, maxSteps=24,
        handsFree=False, numbers=[], choices=[], annotations=[],
        agentRouteId="openai_sub", agentRouteLabel="Codex", agentModelLabel="gpt-6.1-terra",
        agentRoutingMode="auto", agentRoutes=routes,
        fallbackNotice="Codex rate-limited — switched to Antigravity for this turn.",
    )
    events = []

    def select_route(route_id):
        events.append(("route", route_id))
        fixture["agentRoutingMode"] = "pinned" if route_id else "auto"
        if route_id:
            fixture["agentRouteId"] = route_id

    def dismiss_fallback():
        events.append(("dismiss_fallback",))
        fixture["fallbackNotice"] = ""

    commands = SimpleNamespace(
        snapshot=lambda: dict(fixture), approve=lambda _n: False, cancel=lambda: None,
        listen=lambda: None, configure=lambda *_a: None,
        select_agent_route=select_route, dismiss_fallback_notice=dismiss_fallback,
        key="f8", task_detail="", heard="",
    )
    qml_errors = []
    prev_handler = qInstallMessageHandler(
        lambda _kind, _ctx, msg: qml_errors.append(str(msg))
        if (".qml:" in str(msg) or "Binding loop" in str(msg)) else None
    )
    panel = CommandPanel(commands)
    try:
        panel.refresh()
        QTest.qWait(50)
        dock_root = panel.dock.rootObject()
        assert dock_root.property("activeEngineLabel") == "Codex · gpt-6.1-terra"

        # Fallback chip visible and dismissible.
        fb_card = dock_root.findChild(QQuickItem, "dockFallbackNoticeCard")
        fb_text = dock_root.findChild(QQuickItem, "dockFallbackNoticeText")
        fb_dismiss = dock_root.findChild(QQuickItem, "dockDismissFallbackButton")
        assert fb_card is not None and fb_card.isVisible()
        assert "Antigravity" in fb_text.property("text")
        assert QMetaObject.invokeMethod(fb_dismiss, "click")
        QTest.qWait(40)
        assert ("dismiss_fallback",) in events
        assert not fb_card.isVisible()

        # Quick switcher popover lists Auto (Ranked) + 5 routes; paid un-opted routes are disabled.
        def _visual_child(item, target_name):
            if item.objectName() == target_name:
                return item
            for child in item.childItems():
                found = _visual_child(child, target_name)
                if found is not None:
                    return found
            return None

        dock_root.setProperty("pickerOpen", True)
        QTest.qWait(50)
        auto_opt = _visual_child(dock_root, "dockRouteOption-auto")
        agy_opt = _visual_child(dock_root, "dockRouteOption-antigravity_sub")
        paid_opt = _visual_child(dock_root, "dockRouteOption-openai_paid")
        assert auto_opt is not None and auto_opt.isVisible()
        assert agy_opt is not None and agy_opt.isEnabled()
        assert paid_opt is not None and not paid_opt.isEnabled()

        assert QMetaObject.invokeMethod(agy_opt, "click")
        QTest.qWait(40)
        assert ("route", "antigravity_sub") in events
        dock_root.setProperty("pickerOpen", True)
        QTest.qWait(30)
        assert QMetaObject.invokeMethod(auto_opt, "click")
        QTest.qWait(40)
        assert ("route", "") in events
        assert not qml_errors, qml_errors
    finally:
        panel.dispose()
        QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)
        qt_app.processEvents()
        qInstallMessageHandler(prev_handler)


def test_v0161_spotlight_circle_step_and_pinned_annotations_overlay(qt_app):
    from PySide6.QtCore import qInstallMessageHandler
    from PySide6.QtGui import QGuiApplication

    screen = QGuiApplication.primaryScreen()
    geom = screen.geometry()
    dpr = float(screen.devicePixelRatio() or 1.0)
    ox, oy = geom.x(), geom.y()

    marks = [
        {
            "id": "st1", "kind": "step", "screen": 1, "stepNumber": 1,
            "rect": [ox + round(84 * dpr), oy + round(110 * dpr), round(220 * dpr), round(76 * dpr)],
            "targetRect": [ox + round(84 * dpr), oy + round(110 * dpr), round(220 * dpr), round(76 * dpr)],
            "start": [ox + round(194 * dpr), oy + round(232 * dpr)],
            "end": [ox + round(194 * dpr), oy + round(190 * dpr)],
            "labelRect": [ox + round(84 * dpr), oy + round(232 * dpr), round(240 * dpr), round(56 * dpr)],
            "text": "Click Export to save report",
            "color": "aurora", "placement": "below", "arrow": True, "curved": False,
            "spotlight": True, "pin": False,
        },
        {
            "id": "cir1", "kind": "circle", "screen": 1, "stepNumber": 0,
            "rect": [ox + round(430 * dpr), oy + round(130 * dpr), round(76 * dpr), round(76 * dpr)],
            "targetRect": [ox + round(430 * dpr), oy + round(130 * dpr), round(76 * dpr), round(76 * dpr)],
            "start": None, "end": None,
            "labelRect": [ox + round(376 * dpr), oy + round(62 * dpr), round(210 * dpr), round(54 * dpr)],
            "text": "Live sync toggle pinned",
            "color": "cyan", "placement": "above", "arrow": False, "curved": False,
            "spotlight": True, "pin": True,
        },
    ]

    fixture = dict(
        number=70, assistant=True, enabled=True, key="f8", rect=None, visible=False,
        phase="idle", title="Ready", message="", steps=[], seconds=0,
        taskProvider="", taskModel="gpt-6.1-terra",
        taskModels=["gpt-6.1-terra", "gpt-6.2-sol", "gpt-6.3-astra"],
        openaiTasksReady=True, tasks=True, runningTask=False, step=0, maxSteps=24,
        handsFree=False, numbers=[], choices=[],
        annotations=marks, pinnedAnnotationCount=1, hasPinnedAnnotations=True,
    )
    commands = SimpleNamespace(
        snapshot=lambda: dict(fixture), approve=lambda _n: False, cancel=lambda: None,
        listen=lambda: None, configure=lambda *_a: None,
        clear_annotations=lambda: fixture.update(annotations=[], pinnedAnnotationCount=0, hasPinnedAnnotations=False),
        key="f8", task_detail="", heard="",
    )
    qml_errors = []
    prev_handler = qInstallMessageHandler(
        lambda _kind, _ctx, msg: qml_errors.append(str(msg))
        if (".qml:" in str(msg) or "Binding loop" in str(msg)) else None
    )
    panel = CommandPanel(commands)
    try:
        panel.refresh()
        QTest.qWait(220)
        assert len(panel.annotations) == 1
        overlay = next(iter(panel.annotations.values()))
        ann_root = overlay.rootObject()
        assert ann_root.property("hasSpotlight") is True
        assert ann_root.findChild(QQuickItem, "annotationSpotlightCanvas").isVisible()
        assert ann_root.findChild(QQuickItem, "annotationCircleCanvas") is not None

        frames = panel.grab_annotations()
        assert len(frames) == 1
        img = next(iter(frames.values()))
        assert not img.isNull() and any(b != 0 for b in bytes(img.constBits()))

        dock_root = panel.dock.rootObject()
        pinned_pill = dock_root.findChild(QQuickItem, "dockPinnedAnnotationsPill")
        clear_btn = dock_root.findChild(QQuickItem, "dockClearAnnotationsButton")
        assert pinned_pill is not None and pinned_pill.isVisible()
        assert clear_btn is not None and clear_btn.isVisible()
        assert not qml_errors, qml_errors
    finally:
        panel.dispose()
        QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)
        qt_app.processEvents()
        qInstallMessageHandler(prev_handler)


def test_v0162_dock_vision_notice_and_recent_runs_forwarding(qt_app):
    from PySide6.QtCore import QCoreApplication, QEvent, QMetaObject, qInstallMessageHandler
    from PySide6.QtQuick import QQuickItem

    dismissed = []
    fixture = dict(
        number=80, assistant=True, enabled=True, key="f8", rect=None, visible=False,
        phase="idle", title="Ready", message="", steps=[], seconds=0,
        taskProvider="", taskModel="gemini-helium-medium",
        taskModels=["gemini-helium-high", "gemini-helium-medium"],
        openaiTasksReady=False, tasks=True, runningTask=False, step=0, maxSteps=24,
        handsFree=False, numbers=[], choices=[], annotations=[],
        agentRouteId="antigravity_sub", agentRouteLabel="Antigravity", agentModelLabel="Helium Medium",
        agentRoutingMode="auto", fallbackNotice="",
        visionNotice="Using Antigravity (controls + OCR only) — sign in to Codex or add a Gemini Free key for screen vision.",
        recentRuns=[
            {
                "timestampUtc": "2026-12-31T08:15:42Z", "mode": "ask",
                "routeId": "antigravity_sub", "routeLabel": "Antigravity", "model": "gemini-helium-medium",
                "turns": 1, "wallMs": 3200, "failovers": 0, "fallbackReason": "",
                "estimatedCostUsd": 0.0, "costTier": "sub", "outcome": "reply", "visionPreferred": True,
            }
        ],
    )

    def _dismiss_vision():
        dismissed.append(True)
        fixture["visionNotice"] = ""

    commands = SimpleNamespace(
        snapshot=lambda: dict(fixture), approve=lambda _n: False, cancel=lambda: None,
        listen=lambda: None, configure=lambda *_a: None,
        dismiss_vision_notice=_dismiss_vision,
        key="f8", task_detail="", heard="",
    )
    qml_errors = []
    prev_handler = qInstallMessageHandler(
        lambda _kind, _ctx, msg: qml_errors.append(str(msg))
        if (".qml:" in str(msg) or "Binding loop" in str(msg)) else None
    )
    panel = CommandPanel(commands)
    try:
        panel.refresh()
        QTest.qWait(50)
        assert panel.last["visionNotice"].startswith("Using Antigravity")
        assert len(panel.last["recentRuns"]) == 1

        dock_root = panel.dock.rootObject()
        v_card = dock_root.findChild(QQuickItem, "dockVisionNoticeCard")
        v_text = dock_root.findChild(QQuickItem, "dockVisionNoticeText")
        v_dismiss = dock_root.findChild(QQuickItem, "dockDismissVisionButton")
        assert v_card is not None and v_card.isVisible()
        assert "controls + OCR only" in v_text.property("text")
        assert QMetaObject.invokeMethod(v_dismiss, "click")
        QTest.qWait(40)
        assert dismissed == [True]
        assert not v_card.isVisible()
        assert not qml_errors, qml_errors
    finally:
        panel.dispose()
        QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)
        qt_app.processEvents()
        qInstallMessageHandler(prev_handler)


def test_v0163_dock_prompt_history_recall_retry_and_followup(qt_app):
    from PySide6.QtCore import QCoreApplication, QEvent, QMetaObject, Qt, qInstallMessageHandler
    from PySide6.QtQuick import QQuickItem

    submitted = []
    focused = []
    fixture = dict(
        number=88, assistant=True, enabled=True, key="f8", rect=None, visible=True,
        phase="result", title="Desktop task", message="Task completed · 2 actions",
        agentReply="Opened Billing Alerts on Display 1.",
        replyKind="done", awaitingReply=False, pausedTask=False, persistentCard=False,
        earlierReplies=["Earlier screen summary"],
        steps=[], seconds=0, taskProvider="openai", taskModel="gpt-6.1-terra",
        taskModels=["gpt-6.1-terra"], openaiTasksReady=True, tasks=True,
        runningTask=False, step=0, maxSteps=24, handsFree=False, numbers=[], choices=[], annotations=[],
        promptHistory=["Open Calculator", "Check billing tab"],
        lastPrompt="Check billing tab",
    )
    commands = SimpleNamespace(
        snapshot=lambda: dict(fixture), approve=lambda _n: False, cancel=lambda: None,
        listen=lambda: None, configure=lambda *_a: None,
        run_text=lambda text: submitted.append(text) or True,
        key="f8", task_detail="", heard="",
    )
    qml_errors = []
    prev_handler = qInstallMessageHandler(
        lambda _kind, _ctx, msg: qml_errors.append(str(msg))
        if (".qml:" in str(msg) or "Binding loop" in str(msg)) else None
    )
    panel = CommandPanel(commands)
    try:
        panel.refresh()
        QTest.qWait(60)
        dock_root = panel.dock.rootObject()
        # Pass promptHistory / lastPrompt directly via info as well (compatible both before & after command_panel.py forwards them).
        info_copy = dict(panel.last or fixture)
        info_copy["promptHistory"] = ["Open Calculator", "Check billing tab"]
        info_copy["lastPrompt"] = "Check billing tab"
        dock_root.setProperty("info", info_copy)
        QTest.qWait(40)

        # Quick actions on completed card: Retry + Follow up visible when not inputActive.
        retry_btn = dock_root.findChild(QQuickItem, "dockRetryButton")
        followup_btn = dock_root.findChild(QQuickItem, "dockFollowUpButton")
        assert retry_btn is not None and retry_btn.isVisible()
        assert followup_btn is not None and followup_btn.isVisible()

        # Click Retry -> submits lastPrompt cleanly.
        assert QMetaObject.invokeMethod(retry_btn, "click")
        QTest.qWait(30)
        assert submitted == ["Check billing tab"]

        # Click Follow up -> triggers requestFocus & focuses promptField.
        dock_root.requestFocus.connect(lambda: focused.append(True))
        assert QMetaObject.invokeMethod(followup_btn, "click")
        QTest.qWait(30)
        assert focused == [True]

        # Up/Down prompt recall preserves unsent draft; Alt+Up still browses earlier replies.
        prompt_field = dock_root.findChild(QQuickItem, "dockPromptInput")
        assert prompt_field is not None
        prompt_field.setProperty("text", "My unsent draft")
        assert dock_root.navigateHistory(-1) is True
        assert prompt_field.property("text") == "Check billing tab"
        assert dock_root.navigateHistory(-1) is True
        assert prompt_field.property("text") == "Open Calculator"
        assert dock_root.navigateHistory(1) is True
        assert prompt_field.property("text") == "Check billing tab"
        assert dock_root.navigateHistory(1) is True
        assert prompt_field.property("text") == "My unsent draft"

        # Alt+Up browse still works independently via browseReply.
        assert dock_root.property("canBrowse") is True
        dock_root.browseReply(1)
        QTest.qWait(20)
        assert dock_root.property("browsing") is True
        assert not retry_btn.isVisible()
        assert not followup_btn.isVisible()

        assert not qml_errors, qml_errors
    finally:
        panel.dispose()
        QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)
        qt_app.processEvents()
        qInstallMessageHandler(prev_handler)


def test_v0166_hands_free_listening_shows_pause_mic_and_resumes_listen(qt_app):
    from PySide6.QtCore import QCoreApplication, QEvent, qInstallMessageHandler
    from PySide6.QtQuick import QQuickItem

    fixture = dict(
        number=92, assistant=True, enabled=True, key="f8", rect=None, visible=True,
        phase="listening", title="Listening", message="", steps=[], seconds=0,
        taskProvider="openai", taskModel="gpt-6.1-terra", taskModels=["gpt-6.1-terra"],
        openaiTasksReady=True, tasks=True, runningTask=False, step=0, maxSteps=24,
        handsFree=True, numbers=[], choices=[], annotations=[],
    )
    commands = SimpleNamespace(
        snapshot=lambda: dict(fixture), approve=lambda _n: False, cancel=lambda: None,
        listen=lambda: None, configure=lambda *_a: None, key="f8", task_detail="", heard="",
    )
    qml_errors = []
    prev_handler = qInstallMessageHandler(
        lambda _kind, _ctx, msg: qml_errors.append(str(msg))
        if (".qml:" in str(msg) or "Binding loop" in str(msg)) else None
    )
    panel = CommandPanel(commands)
    try:
        panel.refresh()
        QTest.qWait(50)
        dock_root = panel.dock.rootObject()
        stop_btn = dock_root.findChild(QQuickItem, "dockStopButton")
        listen_btn = dock_root.findChild(QQuickItem, "listenAssistant")
        assert stop_btn is not None and stop_btn.isVisible()
        assert stop_btn.property("text") == "Pause mic"
        assert listen_btn is not None and not listen_btn.isVisible()

        # Pausing continuous listening shows clear "Listen" button cleanly.
        fixture.update(phase="idle", visible=False, handsFree=False)
        panel.refresh()
        QTest.qWait(40)
        assert listen_btn.isVisible() and listen_btn.property("text") == "Listen"
        assert not stop_btn.isVisible()
        assert not qml_errors, qml_errors
    finally:
        panel.dispose()
        QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)
        qt_app.processEvents()
        qInstallMessageHandler(prev_handler)
