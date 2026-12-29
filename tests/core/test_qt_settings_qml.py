"""The real QML correction editor stays keyboard-reachable on short displays."""
from pathlib import Path
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("QT_QUICK_BACKEND", "software")
os.environ.setdefault("QT_QUICK_CONTROLS_STYLE", "Basic")

import pytest
from PySide6.QtCore import QEvent, QMetaObject, QPointF, Qt, QUrl, qInstallMessageHandler
from PySide6.QtQml import QQmlApplicationEngine
from PySide6.QtQuick import QQuickItem
from PySide6.QtQuickControls2 import QQuickStyle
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
    QQuickStyle.setStyle("Basic")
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


def test_commands_page_preserves_object_names_and_exposes_openai_model_and_hotkey():
    QQuickStyle.setStyle("Basic")
    app = QApplication.instance() or QApplication(["commands-qml-test"])
    app.setQuitOnLastWindowClosed(False)
    bridge = AuroraBridge(offline=True, start_timer=False)
    bridge._publish(
        commandsSupported=True,
        clientEnabled=True,
        openaiKeyPresent=True,
        openaiTasksReady=True,
        taskProvider="openai",
        taskModel="gpt-6.1-terra",
        taskModels=["gpt-6.1-terra", "gpt-6.2-sol", "gpt-6.3-astra"],
        agentBarHotkey="ctrl+space",
        agentBarHotkeyChoices=[
            {"id": "ctrl+space", "label": "Ctrl + Space"},
            {"id": "alt+space", "label": "Alt + Space"},
            {"id": "f8", "label": "F8"},
            {"id": "f9", "label": "F9"},
            {"id": "f10", "label": "F10"},
            {"id": "", "label": "Off"},
        ],
        assistantAutoEnable=False,
        commands={
            "enabled": True,
            "assistant": True,
            "tasks": True,
            "busy": False,
            "phase": "idle",
            "title": "Ready",
            "message": "",
            "key": "f8",
            "helium": False,
            "vision": False,
            "ai": {"connected": True, "cap": 1, "share": False},
            "taskProvider": "openai",
            "taskModel": "gpt-6.1-terra",
            "taskModels": ["gpt-6.1-terra", "gpt-6.2-sol", "gpt-6.3-astra"],
            "openaiTasksReady": True,
            "history": [],
        },
    )
    errors = []
    previous = qInstallMessageHandler(
        lambda _kind, _context, message: errors.append(str(message))
        if ".qml:" in str(message) else None
    )
    engine = QQmlApplicationEngine()
    engine.setInitialProperties({"backend": bridge})
    try:
        engine.load(QUrl.fromLocalFile(str(ROOT / "ui/aurora/Main.qml")))
        assert engine.rootObjects(), errors
        window = engine.rootObjects()[0]
        window.resize(1120, 780)
        window.setProperty("currentPage", "Commands")
        QTest.qWait(120)

        for name in (
            "commandsView", "toggleCommands", "startAssistant", "assistantText",
            "runAssistantText", "desktopTasks", "assistantLabels", "visionOptIn",
            "practiceCommand", "providerOpenai", "providerGemini", "providerHelium",
            "taskModelSelector", "agentBarHotkeySelector", "openaiKeyStatusBadge",
            "assistantAutoEnableCheck", "openAgentBarButton", "toggleAdvancedCommands",
        ):
            assert window.findChild(QQuickItem, name) is not None, f"Missing objectName {name}"

        commands_view = window.findChild(QQuickItem, "commandsView")
        assert commands_view.property("advancedOpen") is False
        assert window.findChild(QQuickItem, "openAgentBarButton").isVisible()
        assert window.findChild(QQuickItem, "desktopTasks").isVisible()
        adv_btn = window.findChild(QQuickItem, "toggleAdvancedCommands")
        assert QMetaObject.invokeMethod(adv_btn, "click")
        QTest.qWait(30)
        assert commands_view.property("advancedOpen") is True

        model_combo = window.findChild(QQuickItem, "taskModelSelector")
        assert list(model_combo.property("model")) == ["gpt-6.1-terra", "gpt-6.2-sol", "gpt-6.3-astra"]
        assert model_combo.property("currentIndex") == 0
        hotkey_combo = window.findChild(QQuickItem, "agentBarHotkeySelector")
        assert hotkey_combo.property("currentIndex") == 0

        window.resize(900, 620)
        window.show()
        window.requestActivate()
        QTest.qWait(70)
        controls = window.contentItem()
        tasks = visual_child(controls, "desktopTasks")
        assert tasks.property("checked") and tasks.isEnabled()
        assert 0 < tasks.mapToScene(QPointF()).y() < window.height() - tasks.height()
        hotkey_combo.forceActiveFocus(Qt.FocusReason.TabFocusReason)
        QTest.qWait(20)
        assert hotkey_combo.mapToScene(QPointF()).y() + hotkey_combo.height() <= window.height()
        tab = visual_child(controls, "agentTab0")
        tab.forceActiveFocus(Qt.FocusReason.BacktabFocusReason)
        QTest.qWait(20)
        assert tab.mapToScene(QPointF()).y() >= 0
        for key, index in ((Qt.Key_Right, 1), (Qt.Key_End, 3), (Qt.Key_Right, 0),
                           (Qt.Key_Left, 3), (Qt.Key_Home, 0)):
            QTest.keyClick(window, key)
            assert commands_view.property("section") == index
            assert visual_child(controls, f"agentTab{index}").hasActiveFocus()

        ask = visual_child(controls, "askOnlyButton")
        assert ask.isVisible() and ask.property("text") == "Ask only"
        bridge._publish(commands={**bridge.state["commands"], "askOnly": True})
        QTest.qWait(40)
        assert ask.property("text") == "End Ask"
        assert visual_child(controls, "runAssistantText").property("text") == "Ask"
        assert not visual_child(controls, "agentExample2").isEnabled()
        visual_child(controls, "assistantText").setProperty("text", "Open the file")
        bridge._publish(commands={**bridge.state["commands"], "askOnly": False})
        QTest.qWait(30)
        assert visual_child(controls, "assistantText").property("text") == ""

        # An example is an editable draft. It cannot run or replace a request.
        example = visual_child(controls, "agentExample1")
        example.forceActiveFocus(Qt.FocusReason.TabFocusReason)
        QTest.keyClick(window, Qt.Key_Space)
        request = visual_child(controls, "assistantText")
        assert request.hasActiveFocus()
        assert request.property("text") == "Guide me through "
        assert not visual_child(controls, "agentExample0").isEnabled()
        assert visual_child(controls, "runAssistantText").isEnabled()

        # Explicit Helium stays selected even if a stale Auto state still has a
        # usable OpenAI key. Never offer an unrelated model or scope description.
        bridge._publish(reducedMotion=True, effectiveTaskProvider="openai",
                        commands={**bridge.state["commands"], "taskProvider": "helium",
                                  "effectiveTaskProvider": "", "tasks": False})
        QTest.qWait(20)
        assert not model_combo.isVisible()
        assert "Helium" in visual_child(controls, "agentScopeLabel").property("text")
        assert not tasks.isEnabled() and not tasks.property("checked")
        assert request.property("text") == "Guide me through "
        bridge._publish(commands={**bridge.state["commands"], "phase": "result",
                                  "message": "Task paused · More information needed",
                                  "persistentCard": True, "awaitingReply": True})
        QTest.qWait(20)
        assert visual_child(controls, "openAgentBarButton").property("text") == "Open conversation"
        assert visual_child(controls, "runAssistantText").property("text") == "Reply"
        assert visual_child(controls, "agentStatusHeading").property("text") == "A question for you"
        assert not errors, errors
        window.hide()
    finally:
        engine.deleteLater()
        app.sendPostedEvents(None, QEvent.Type.DeferredDelete)
        app.processEvents()
        bridge.close()
        qInstallMessageHandler(previous)


def test_key_phrases_page_renders_9_presets_editor_shortcut_recorder_and_dry_run():
    QQuickStyle.setStyle("Basic")
    app = QApplication.instance() or QApplication(["key-phrases-qml-test"])
    app.setQuitOnLastWindowClosed(False)
    bridge = AuroraBridge(offline=True, start_timer=False)
    presets = [
        {"id": "preset_hey_assistant", "phrase": "Hey assistant", "target": "action:agent_listen", "targetType": "action", "targetLabel": "Start Agent Listening", "aliases": [], "aliasesText": "", "enabled": True, "singleWordFuzzy": False},
        {"id": "preset_hey_skydive", "phrase": "Hey Skydive", "target": "ctrl+shift+space", "targetType": "hotkey", "targetLabel": "Ctrl + Shift + Space", "aliases": [], "aliasesText": "", "enabled": True, "singleWordFuzzy": False},
        {"id": "preset_escape", "phrase": "Escape", "target": "escape", "targetType": "hotkey", "targetLabel": "Esc", "aliases": [], "aliasesText": "", "enabled": True, "singleWordFuzzy": False},
        {"id": "preset_copy_this", "phrase": "Copy this", "target": "ctrl+c", "targetType": "hotkey", "targetLabel": "Ctrl + C", "aliases": [], "aliasesText": "", "enabled": True, "singleWordFuzzy": False},
        {"id": "preset_paste_this", "phrase": "Paste this", "target": "ctrl+v", "targetType": "hotkey", "targetLabel": "Ctrl + V", "aliases": [], "aliasesText": "", "enabled": True, "singleWordFuzzy": False},
        {"id": "preset_select_all", "phrase": "Select all", "target": "ctrl+a", "targetType": "hotkey", "targetLabel": "Ctrl + A", "aliases": [], "aliasesText": "", "enabled": True, "singleWordFuzzy": False},
        {"id": "preset_cut_this", "phrase": "Cut this", "target": "ctrl+x", "targetType": "hotkey", "targetLabel": "Ctrl + X", "aliases": [], "aliasesText": "", "enabled": True, "singleWordFuzzy": False},
        {"id": "preset_scroll_up", "phrase": "Scroll up", "target": "action:scroll_up", "targetType": "action", "targetLabel": "Scroll up", "aliases": [], "aliasesText": "", "enabled": True, "singleWordFuzzy": False},
        {"id": "preset_scroll_down", "phrase": "Scroll down", "target": "action:scroll_down", "targetType": "action", "targetLabel": "Scroll down", "aliases": [], "aliasesText": "", "enabled": True, "singleWordFuzzy": False},
    ]
    bridge._publish(
        keyPhrasesSupported=True,
        keyPhrasesPlaybackSupported=True,
        keyPhrasesEnabled=False,
        keyPhrasesInDictation=True,
        keyPhrasesRoute="ubuntu-gpu-openai",
        keyPhrasesFeedback="tick",
        keyPhrasesMatchMode="balanced",
        keyPhrasesSensitivity="balanced",
        keyPhrasesRuntimeState="off",
        keyPhrasesRuntimeLabel="Off",
        keyPhrasesRouteReady=True,
        keyPhrases=presets,
        keyPhraseActionChoices=[
            {"id": "action:agent_bar", "label": "Open Agent Bar"},
            {"id": "action:agent_listen", "label": "Start Agent Listening"},
            {"id": "action:stop_agent", "label": "Stop Agent Task"},
            {"id": "action:toggle_hands_free", "label": "Toggle Hands-Free Dictation"},
            {"id": "action:scroll_up", "label": "Scroll up"},
            {"id": "action:scroll_down", "label": "Scroll down"},
        ],
    )
    errors = []
    previous = qInstallMessageHandler(
        lambda _kind, _context, message: errors.append(str(message))
        if ".qml:" in str(message) else None
    )
    engine = QQmlApplicationEngine()
    engine.setInitialProperties({"backend": bridge})
    try:
        engine.load(QUrl.fromLocalFile(str(ROOT / "ui/aurora/Main.qml")))
        assert engine.rootObjects(), errors
        window = engine.rootObjects()[0]
        window.resize(1280, 820)
        window.setProperty("currentPage", "Key Phrases")
        QTest.qWait(120)

        for name in (
            "keyPhrasesView", "keyPhrasesRuntimeBadge", "toggleKeyPhrasesMaster",
            "keyPhrasesEnabledCheck", "keyPhrasesInDictationCheck", "keyPhrasesPlaybackSwitch",
            "keyPhrasesRouteSelector", "keyPhrasesFeedbackSelector",
            "keyPhrasesMatchModeSelector", "keyPhrasesSensitivitySelector",
            "addKeyPhraseButton", "resetKeyPhrasesButton",
            "keyPhraseDryRunInput", "keyPhraseDryRunButton",
            "toggleKeyPhraseActivityButton",
        ):
            assert window.findChild(QQuickItem, name) is not None, f"Missing objectName {name}"

        for idx in range(9):
            assert visual_child(window.contentItem(), f"keyPhraseRow-{idx}") is not None, f"Missing preset row {idx}"

        playback = window.findChild(QQuickItem, "keyPhrasesPlaybackSwitch")
        detail = window.findChild(QQuickItem, "keyPhrasesPlaybackDetail")
        for mode, label, message in (("paused_playback", "Paused · Playback", "Waiting for quiet"),
                                     ("paused_meter", "Paused · Output unavailable", "Check your default sound device")):
            window.resize(900, 620)
            bridge._publish(keyPhrasesEnabled=True, keyPhrasesPausePlayback=True,
                            keyPhrasesRuntimeState=mode, keyPhrasesRuntimeLabel=label)
            QTest.qWait(80)
            assert playback.isVisible() and playback.property("checked")
            assert message in detail.property("text")
            assert detail.mapToScene(QPointF(0, detail.height())).y() <= window.height()
        bridge._publish(keyPhrasesPlaybackSupported=False)
        QTest.qWait(50)
        assert not playback.isVisible()
        window.resize(1280, 820)

        # Live dry-run tester invokes real AuroraBridge.dryRunKeyPhrase with zero OS input.
        dry_input = window.findChild(QQuickItem, "keyPhraseDryRunInput")
        dry_input.setProperty("text", "Hey sky dive")
        QTest.qWait(30)
        res_match = window.findChild(QQuickItem, "keyPhrasesView").property("dryRunResult")
        res_match = res_match.toVariant() if hasattr(res_match, "toVariant") else res_match
        assert res_match["matched"] is True and res_match["target"] == "ctrl+shift+space"
        dry_input.setProperty("text", "Can you escape this")
        QTest.qWait(30)
        res_reject = window.findChild(QQuickItem, "keyPhrasesView").property("dryRunResult")
        res_reject = res_reject.toVariant() if hasattr(res_reject, "toVariant") else res_reject
        assert res_reject["matched"] is False

        view = window.findChild(QQuickItem, "keyPhrasesView")
        add_btn = window.findChild(QQuickItem, "addKeyPhraseButton")
        assert QMetaObject.invokeMethod(add_btn, "click")
        QTest.qWait(40)
        assert view.property("editorOpen") is True

        # Click-to-record shortcut captures Ctrl+Shift+Space headlessly without OS input injection.
        record_btn = window.findChild(QQuickItem, "recordHotkeyButton")
        assert record_btn is not None and QMetaObject.invokeMethod(record_btn, "click")
        QTest.qWait(20)
        assert view.property("recordingShortcut") is True
        QTest.keyClick(
            window,
            Qt.Key.Key_Space,
            Qt.KeyboardModifier.ControlModifier | Qt.KeyboardModifier.ShiftModifier,
        )
        QTest.qWait(20)
        assert view.property("recordingShortcut") is False
        assert view.property("editTarget") == "ctrl+shift+space"

        # Switching to CtrlSpeak Action selector exposes all 6 built-in actions incl. Scroll up/down.
        action_btn = window.findChild(QQuickItem, "targetTypeAction")
        assert action_btn is not None and QMetaObject.invokeMethod(action_btn, "click")
        QTest.qWait(20)
        action_combo = window.findChild(QQuickItem, "keyPhraseActionSelector")
        action_ids = [item["id"] for item in action_combo.property("model")]
        assert action_ids == [
            "action:agent_bar", "action:agent_listen", "action:stop_agent",
            "action:toggle_hands_free", "action:scroll_up", "action:scroll_down",
        ]

        # Packaging invariants: new QML page & SVG icon exist under bundled PyInstaller folders.
        assert (ROOT / "ui/aurora/KeyPhrasesPage.qml").is_file()
        assert (ROOT / "assets/aurora/keyphrases.svg").is_file()
        spec_text = (ROOT / "packaging/CtrlSpeak_v0.7.spec").read_text(encoding="utf-8")
        assert "'ui' / 'aurora'" in spec_text and "'assets' / 'aurora'" in spec_text
        assert not errors, errors
        window.hide()
    finally:
        engine.deleteLater()
        app.sendPostedEvents(None, QEvent.Type.DeferredDelete)
        app.processEvents()
        bridge.close()
        qInstallMessageHandler(previous)
