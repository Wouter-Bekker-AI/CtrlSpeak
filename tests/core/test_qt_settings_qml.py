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

        # Switching to Assistant Prompt target reveals prompt input + 3 example chips and builds canonical "prompt:..." target.
        prompt_btn = window.findChild(QQuickItem, "targetTypePrompt")
        assert prompt_btn is not None and QMetaObject.invokeMethod(prompt_btn, "click")
        QTest.qWait(20)
        prompt_input = window.findChild(QQuickItem, "keyPhrasePromptInput")
        assert prompt_input is not None and prompt_input.isVisible()
        ex0 = visual_child(window.contentItem(), "keyPhrasePromptExample-0")
        assert ex0 is not None and QMetaObject.invokeMethod(ex0, "click")
        QTest.qWait(20)
        assert view.property("editTarget") == "prompt:Maximize the video that is playing"

        # Verify qt_gui._handle_key_phrase_prompt / _handle_key_phrase_action("prompt:...") safety dispatch.
        from types import SimpleNamespace
        from utils import qt_gui, system as sys_mod
        ran = []
        orig_cmd = getattr(sys_mod, "commands", None)
        orig_enabled = getattr(sys_mod, "client_enabled", False)
        orig_panel = qt_gui._command_panel
        try:
            busy_flag = {"busy": False}
            sys_mod.client_enabled = True
            sys_mod.commands = SimpleNamespace(
                assistant=SimpleNamespace(enabled=True),
                busy=lambda: busy_flag["busy"],
                run_text=lambda txt: ran.append(txt) or True,
            )
            qt_gui._command_panel = SimpleNamespace(refresh=lambda: None)
            assert qt_gui._handle_key_phrase_action("prompt:Maximize the video that is playing") is True
            assert ran == ["Maximize the video that is playing"]
            busy_flag["busy"] = True
            assert qt_gui._handle_key_phrase_prompt("Should not interrupt busy task") is False
            assert len(ran) == 1
        finally:
            sys_mod.commands = orig_cmd
            sys_mod.client_enabled = orig_enabled
            qt_gui._command_panel = orig_panel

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


def test_agent_routing_panel_renders_5_routes_controls_paid_opt_in_budget_cooldown_and_task_activity():
    from PySide6.QtCore import QObject, Slot

    QQuickStyle.setStyle("Basic")
    app = QApplication.instance() or QApplication(["agent-routing-qml-test"])
    app.setQuitOnLastWindowClosed(False)

    calls = []

    class RoutingSpyBridge(AuroraBridge):
        @Slot(str, str)
        def setAgentRoutingMode(self, mode, pinned_route):
            calls.append(("mode", mode, pinned_route))

        @Slot(str, int)
        def moveAgentRoute(self, route_id, direction):
            calls.append(("move", route_id, direction))

        @Slot(str, bool)
        def setAgentRouteEnabled(self, route_id, enabled):
            calls.append(("enable", route_id, enabled))

        @Slot(str, str)
        def setAgentRouteModel(self, route_id, model_id):
            calls.append(("model", route_id, model_id))

        @Slot(str, bool, bool)
        def setAgentPaidPolicy(self, route_id, paid_opt_in, allow_paid_fallback):
            calls.append(("paid_policy", route_id, paid_opt_in, allow_paid_fallback))

        @Slot(str, float, str, float)
        def setAgentRouteBudget(self, route_id, promo_usd, promo_expiry, spending_limit_usd):
            calls.append(("budget", route_id, round(promo_usd, 2), promo_expiry, round(spending_limit_usd, 2)))

        @Slot(str)
        def resetAgentRouteSpend(self, route_id):
            calls.append(("reset_spend", route_id))

        @Slot(str)
        def resetAgentRouteCooldown(self, route_id):
            calls.append(("reset_cooldown", route_id))

        @Slot(str, str, result=bool)
        def saveAgentRouteKey(self, route_id, key):
            calls.append(("save_key", route_id, bool(key)))
            return True

        @Slot(str)
        def clearAgentRouteKey(self, route_id):
            calls.append(("clear_key", route_id))

        @Slot()
        def copySttOpenAIKeyToAgent(self):
            calls.append(("copy_stt_key",))

        @Slot(str)
        def importLegacyGeminiKeyToAgent(self, route_id):
            calls.append(("import_legacy_gemini", route_id))

        @Slot()
        def refreshAgentRoutes(self):
            calls.append(("refresh",))

        @Slot()
        def refreshAgentRoutesIfStale(self):
            calls.append(("refresh_if_stale",))

        @Slot(str, result=bool)
        def setGeminiScope(self, scope):
            calls.append(("gemini_scope", scope))
            return True

        @Slot(str, result=bool)
        def testGeminiGeneration(self, rid):
            calls.append(("generate", rid))
            return True

        @Slot(bool, result=bool)
        def confirmGeminiFreeTier(self, enabled):
            calls.append(("tier", enabled))
            return True

        @Slot(str)
        def testAgentRoute(self, route_id):
            calls.append(("test_route", route_id))

        @Slot()
        def dismissAgentFallbackNotice(self):
            calls.append(("dismiss_fallback",))

        @Slot()
        def dismissVisionNotice(self):
            calls.append(("dismiss_vision",))

        @Slot(result=bool)
        def copyDiagnosticReport(self):
            calls.append(("copy_diagnostics",))
            return True

        @Slot(bool)
        def setAssistantStartListening(self, enabled):
            calls.append(("start_listening", enabled))

        @Slot(str)
        def setAssistantApprovalMode(self, mode):
            calls.append(("approval_mode", mode))

    bridge = RoutingSpyBridge(offline=True, start_timer=False)
    sample_routing = {
        "mode": "auto",
        "pinnedRoute": "",
        "activeRoute": "antigravity_sub",
        "activeRouteLabel": "Antigravity Sub",
        "activeModel": "gemini-helium-high",
        "activeModelLabel": "Helium High",
        "fallbackNotice": "OpenAI Subscription rate-limited (42s cooldown) — automatically switched to Antigravity Subscription.",
        "visionNotice": "Using Antigravity (controls + OCR only) — sign in to Codex or add a Gemini Free key for screen vision.",
        "lastFailoverReason": "rate_limited",
        "sttHasOpenAIKey": True,
        "hasLegacyDecisionKey": True,
        "routes": [
            {
                "id": "openai_sub", "rank": 1, "label": "OpenAI Subscription (Codex CLI)", "shortLabel": "Codex",
                "tier": "subscription", "tierBadge": "SUBSCRIPTION", "enabled": True, "paid": False,
                "paidOptIn": False, "allowPaidFallback": False, "model": "gpt-6.1-terra",
                "models": [{"id": "gpt-6.1-terra", "label": "gpt-6.1-terra"}, {"id": "gpt-6.2-sol", "label": "gpt-6.2-sol"}],
                "capabilities": "Dual-monitor vision, batching & annotations",
                "authKind": "cli", "hasCredential": True, "authDetail": "Logged in using ChatGPT",
                "quotaRemainingPct": -1, "quotaResetIso": "",
                "status": "rate_limited", "statusLabel": "Rate limited", "cooldownRemainingS": 2, "lastError": "",
                "testing": False, "lastTestOk": True, "lastTestLabel": "Verified · ChatGPT CLI · 180 ms", "lastTestMs": 180,
                "avgLatencyMs": 2400, "lastLatencyMs": 2200, "successRatePct": 100, "recentSuccesses": 6, "recentFailures": 0,
                "promoCreditUsd": 0.0, "promoExpiry": "", "promoRemainingUsd": 0.0, "spendingLimitUsd": 0.0,
                "estimatedSpendUsd": 0.0, "billedSpendUsd": 0.0, "promoUsedUsd": 0.0, "calls": 0, "inputTokens": 0, "outputTokens": 0,
            },
            {
                "id": "antigravity_sub", "rank": 2, "label": "Antigravity Subscription (agy CLI)", "shortLabel": "Antigravity",
                "tier": "subscription", "tierBadge": "SUBSCRIPTION", "enabled": True, "paid": False,
                "paidOptIn": False, "allowPaidFallback": False, "model": "gemini-helium-high",
                "models": [{"id": "gemini-helium-high", "label": "Helium High"}, {"id": "gemini-helium-medium", "label": "Helium Medium"}],
                "capabilities": "Text, UI controls & local OCR",
                "authKind": "cli", "hasCredential": True, "authDetail": "Signed in via Antigravity CLI",
                "quotaRemainingPct": 71, "quotaResetIso": "2026-12-30T22:20Z",
                "status": "ready", "statusLabel": "Ready", "cooldownRemainingS": 0, "lastError": "",
                "promoCreditUsd": 0.0, "promoExpiry": "", "promoRemainingUsd": 0.0, "spendingLimitUsd": 0.0,
                "estimatedSpendUsd": 0.0, "billedSpendUsd": 0.0, "promoUsedUsd": 0.0, "calls": 0, "inputTokens": 0, "outputTokens": 0,
            },
            {
                "id": "gemini_free", "rank": 3, "label": "Gemini Free API", "shortLabel": "Gemini Free",
                "tier": "free_api", "tierBadge": "FREE API", "enabled": True, "paid": False,
                "paidOptIn": False, "allowPaidFallback": False, "model": "gemini-3.5-flash-lite",
                "models": [{"id": "gemini-3.5-flash-lite", "label": "Gemini 3.5 Flash-Lite"}],
                "capabilities": "Vision, batching & annotations · Free-tier key",
                "authKind": "api_key", "hasCredential": False, "authDetail": "Separate from Paid Gemini key",
                "quotaRemainingPct": -1, "quotaResetIso": "",
                "status": "unavailable", "statusLabel": "Key needed", "cooldownRemainingS": 0, "lastError": "",
                "promoCreditUsd": 0.0, "promoExpiry": "", "promoRemainingUsd": 0.0, "spendingLimitUsd": 0.0,
                "estimatedSpendUsd": 0.0, "billedSpendUsd": 0.0, "promoUsedUsd": 0.0, "calls": 0, "inputTokens": 0, "outputTokens": 0,
            },
            {
                "id": "gemini_paid", "rank": 4, "label": "Gemini Paid API", "shortLabel": "Gemini Paid",
                "tier": "paid_api", "tierBadge": "PAID · OPT-IN", "enabled": False, "paid": True,
                "paidOptIn": False, "allowPaidFallback": False, "model": "gemini-helium",
                "models": [{"id": "gemini-helium", "label": "Gemini Helium"}],
                "capabilities": "Vision, batching & annotations · Paid project key",
                "authKind": "api_key", "hasCredential": False, "authDetail": "Separate from Free Gemini key",
                "quotaRemainingPct": -1, "quotaResetIso": "",
                "status": "disabled", "statusLabel": "Opt-in required", "cooldownRemainingS": 0, "lastError": "",
                "promoCreditUsd": 10.0, "promoExpiry": "2027-03-31", "promoRemainingUsd": 8.5, "spendingLimitUsd": 5.0,
                "promoDaysLeft": 3, "promoExpiringSoon": True, "budgetUsagePct": 0, "budgetWarning": False,
                "estimatedSpendUsd": 1.5, "billedSpendUsd": 0.0, "promoUsedUsd": 1.5, "calls": 4, "inputTokens": 12000, "outputTokens": 900,
            },
            {
                "id": "openai_paid", "rank": 5, "label": "OpenAI Paid API", "shortLabel": "OpenAI Paid",
                "tier": "paid_api", "tierBadge": "PAID · OPT-IN", "enabled": False, "paid": True,
                "paidOptIn": True, "allowPaidFallback": False, "model": "gpt-6.1-terra",
                "models": [{"id": "gpt-6.1-terra", "label": "gpt-6.1-terra"}, {"id": "gpt-6.2-sol", "label": "gpt-6.2-sol"}],
                "capabilities": "Dual-monitor vision · Dedicated Agent key",
                "authKind": "api_key", "hasCredential": False, "authDetail": "Separate from Dictation STT key",
                "quotaRemainingPct": -1, "quotaResetIso": "",
                "status": "disabled", "statusLabel": "Disabled", "cooldownRemainingS": 0, "lastError": "",
                "promoCreditUsd": 0.0, "promoExpiry": "", "promoRemainingUsd": 0.0, "spendingLimitUsd": 5.0,
                "promoDaysLeft": -1, "promoExpiringSoon": False, "budgetUsagePct": 84, "budgetWarning": True,
                "estimatedSpendUsd": 4.20, "billedSpendUsd": 4.20, "promoUsedUsd": 0.0, "calls": 9, "inputTokens": 18000, "outputTokens": 1200,
            },
        ],
    }
    bridge._publish(
        commandsSupported=True,
        clientEnabled=True,
        assistantAutoEnable=True,
        assistantStartListening=True,
        assistantApprovalMode="dangerous",
        assistantGeminiScope="all",
        agentRouting=sample_routing,
        commands={
            "enabled": True,
            "assistant": True,
            "tasks": True,
            "busy": False,
            "phase": "idle",
            "title": "Ready",
            "message": "",
            "key": "f8",
            "helium": True,
            "vision": False,
            "ai": {"connected": True, "cap": 1, "share": False},
            "agentRouteId": "antigravity_sub",
            "agentRouteLabel": "Antigravity Sub",
            "agentModelLabel": "Helium High",
            "fallbackNotice": sample_routing["fallbackNotice"],
            "lastRun": {
                "version": 1,
                "mode": "run",
                "engine": "antigravity_sub",
                "result": "done",
                "totalMs": 2400,
                "planMs": 1500,
                "observeMs": 320,
                "reviewMs": 0,
                "turns": 2,
                "observations": 2,
                "batches": 1,
                "replans": 0,
                "failovers": 1,
                "fallbackReason": "rate_limited",
                "actions": ["click", "type"],
            },
            "recentRuns": [
                {
                    "timestampUtc": "2026-12-31T08:15:42Z",
                    "mode": "task",
                    "routeId": "antigravity_sub",
                    "routeLabel": "Antigravity Sub",
                    "model": "gemini-helium-medium",
                    "turns": 3,
                    "wallMs": 6420,
                    "failovers": 1,
                    "fallbackReason": "rate_limited",
                    "estimatedCostUsd": 0.0,
                    "costTier": "sub",
                    "outcome": "done",
                    "visionPreferred": False,
                },
                {
                    "timestampUtc": "2026-12-31T08:12:09Z",
                    "mode": "ask",
                    "routeId": "gemini_free",
                    "routeLabel": "Gemini Free",
                    "model": "gemini-3.5-flash-lite",
                    "turns": 1,
                    "wallMs": 2150,
                    "failovers": 0,
                    "fallbackReason": "",
                    "estimatedCostUsd": 0.0,
                    "costTier": "free",
                    "outcome": "reply",
                    "visionPreferred": True,
                },
                {
                    "timestampUtc": "2026-12-31T08:05:30Z",
                    "mode": "guide",
                    "routeId": "openai_paid",
                    "routeLabel": "OpenAI Paid",
                    "model": "gpt-6.1-terra",
                    "turns": 2,
                    "wallMs": 4890,
                    "failovers": 0,
                    "fallbackReason": "",
                    "estimatedCostUsd": 0.004,
                    "costTier": "paid",
                    "outcome": "guide",
                    "visionPreferred": True,
                },
            ],
            "history": [],
        },
    )
    errors = []
    previous = qInstallMessageHandler(
        lambda _kind, _context, message: errors.append(str(message))
        if (".qml:" in str(message) or "Binding loop" in str(message)) else None
    )
    engine = QQmlApplicationEngine()
    engine.setInitialProperties({"backend": bridge})
    try:
        engine.load(QUrl.fromLocalFile(str(ROOT / "ui/aurora/Main.qml")))
        assert engine.rootObjects(), errors
        window = engine.rootObjects()[0]
        window.resize(1280, 820)
        window.setProperty("currentPage", "Commands")
        QTest.qWait(100)

        commands_view = window.findChild(QQuickItem, "commandsView")
        # v0.16.7: Sidebar tab displays "Assistant" while preserving internal page ID "Commands".
        nav_cmd = visual_child(window.contentItem(), "navTab-Commands")
        assert nav_cmd is not None and nav_cmd.property("text") == "Assistant"
        assert visual_child(window.contentItem(), "agentTab2").property("text") == "AI Providers"
        assert window.findChild(QQuickItem, "commandsFallbackBadge").isVisible()
        # Regression check: empty activeRoute with "No engine ready" label must never produce "No engine ready is ready".
        bridge._publish(agentRouting={**sample_routing, "activeRoute": "", "activeRouteLabel": "No engine ready"},
                        commands={**bridge.state["commands"], "assistant": False, "tasks": False, "helium": False,
                                  "agentRouteId": "", "agentRouteLabel": "No engine ready"})
        QTest.qWait(30)
        assert "is ready" not in visual_child(window.contentItem(), "openaiKeyStatusBadge").property("text").lower()
        bridge._publish(agentRouting=sample_routing,
                        commands={**bridge.state["commands"], "assistant": True, "tasks": True, "helium": True,
                                  "agentRouteId": "antigravity_sub", "agentRouteLabel": "Antigravity Sub"})
        QTest.qWait(30)

        # Controls tab shows 5-route AI Providers summary, startup listening switch, 3-option approval selector, & All screens default.
        start_listen_sw = visual_child(window.contentItem(), "assistantStartListeningCheck")
        assert start_listen_sw is not None and start_listen_sw.isVisible()
        assert start_listen_sw.property("checked") is True
        assert QMetaObject.invokeMethod(start_listen_sw, "click")
        QTest.qWait(20)
        assert ("start_listening", False) in calls
        assert visual_child(window.contentItem(), "assistantApprovalModeRow").isVisible()
        assert commands_view.property("geminiScope") == "desktop"
        for obj_name, mode_val in (("approvalModeNone", "none"), ("approvalModeAlways", "always"), ("approvalModeDangerous", "dangerous")):
            btn = visual_child(window.contentItem(), obj_name)
            assert btn is not None and btn.isVisible()
            assert QMetaObject.invokeMethod(btn, "click")
            QTest.qWait(15)
            assert ("approval_mode", mode_val) in calls
        assert visual_child(window.contentItem(), "agentRoutingOverviewRow").isVisible()
        assert visual_child(window.contentItem(), "commandsActiveRoutingPill").isVisible()
        cfg_btn = visual_child(window.contentItem(), "configureAiProvidersButton")
        assert cfg_btn is not None and cfg_btn.isVisible()

        assert visual_child(window.contentItem(), "geminiDesktop").property("primary")
        for option, scope in (("geminiWindow", "window"), ("geminiDesktop", "desktop"), ("geminiText", "text")):
            button = visual_child(window.contentItem(), option)
            assert button.isVisible() and QMetaObject.invokeMethod(button, "click")
            assert ("gemini_scope", scope) in calls

        # Open AI Providers tab via Configure button -> triggers refreshAgentRoutesIfStale & shows all 5 cards.
        assert QMetaObject.invokeMethod(cfg_btn, "click")
        QTest.qWait(120)
        assert commands_view.property("section") == 2
        assert ("refresh_if_stale",) in calls
        root_item = window.contentItem()
        assert visual_child(root_item, "agentRoutingPanel") is not None
        assert visual_child(root_item, "agentRoutingSummaryCard") is not None
        assert visual_child(root_item, "agentRoutingFallbackBanner").isVisible()
        assert visual_child(root_item, "agentRoutingVisionBanner").isVisible()
        assert "Antigravity" in visual_child(root_item, "agentRoutingVisionText").property("text")
        assert QMetaObject.invokeMethod(visual_child(root_item, "dismissAgentVisionButton"), "click")
        QTest.qWait(20)
        assert ("dismiss_vision",) in calls
        assert not visual_child(root_item, "agentRoutingVisionBanner").isVisible()
        for rid in ("openai_sub", "antigravity_sub", "gemini_free", "gemini_paid", "openai_paid"):
            assert visual_child(root_item, f"agentRouteCard-{rid}") is not None, f"Missing card {rid}"

        assert not visual_child(root_item, "generateTest-gemini_free").isEnabled()
        assert not visual_child(root_item, "generateTest-gemini_paid").isEnabled()
        assert "Neither test verifies billing" in visual_child(root_item, "liveTestDescription-gemini_free").property("text")
        assert visual_child(root_item, "testRouteButton-gemini_free").property("text") == "Check"
        assert visual_child(root_item, "checkGeminiPlan").isVisible()

        # Test route button respects Paid Opt-In lock and displays verified inline badge.
        assert visual_child(root_item, "testRouteButton-openai_sub").isEnabled()
        assert not visual_child(root_item, "testRouteButton-gemini_paid").isEnabled()
        assert visual_child(root_item, "routeTestResult-openai_sub").isVisible()
        assert QMetaObject.invokeMethod(visual_child(root_item, "testRouteButton-openai_sub"), "click")
        QTest.qWait(20)
        assert ("test_route", "openai_sub") in calls

        # v0.16.3: Telemetry caption, 80% budget & 7d promo alerts, inline always-visible Pin toggle, Copy diagnostics, and live 1s cooldown ticker.
        tel_label = visual_child(root_item, "routeTelemetry-openai_sub")
        assert tel_label is not None and tel_label.isVisible()
        assert "Avg 2.4s" in tel_label.property("text") and "100% ok (6)" in tel_label.property("text")
        assert visual_child(root_item, "routeBudgetWarning-openai_paid").isVisible()
        assert visual_child(root_item, "routePromoExpiryWarning-gemini_paid").isVisible()

        copy_diag_top = visual_child(root_item, "copyAgentDiagnosticsButton")
        assert copy_diag_top is not None and copy_diag_top.isVisible() and copy_diag_top.isEnabled()
        assert QMetaObject.invokeMethod(copy_diag_top, "click")
        QTest.qWait(20)
        assert ("copy_diagnostics",) in calls
        assert "Copied" in copy_diag_top.property("text")

        pin_agy = visual_child(root_item, "pinRoute-antigravity_sub")
        assert pin_agy is not None and pin_agy.isVisible() and pin_agy.property("text") == "Pin"
        assert QMetaObject.invokeMethod(pin_agy, "click")
        QTest.qWait(20)
        assert ("mode", "pinned", "antigravity_sub") in calls
        bridge._publish(agentRouting={**sample_routing, "mode": "pinned", "pinnedRoute": "antigravity_sub"})
        QTest.qWait(20)
        pin_agy = visual_child(root_item, "pinRoute-antigravity_sub")
        assert pin_agy.property("text") == "Pinned"
        assert QMetaObject.invokeMethod(pin_agy, "click")
        QTest.qWait(20)
        assert ("mode", "auto", "") in calls
        bridge._publish(agentRouting=sample_routing)
        QTest.qWait(20)

        # Live 1s cooldown ticker counts down from 2s -> 1s -> 0s and auto-calls refreshAgentRoutes ONCE.
        panel_obj = visual_child(root_item, "agentRoutingPanel")
        assert panel_obj.property("hasActiveCooldown") is True
        refresh_before = calls.count(("refresh",))
        cooldown_timer = panel_obj.findChild(QObject, "agentCooldownTimer")
        assert cooldown_timer is not None and cooldown_timer.property("running") is True
        cooldown_timer.triggered.emit()
        QTest.qWait(20)
        assert panel_obj.property("cooldownTick") == 1
        assert calls.count(("refresh",)) == refresh_before
        cooldown_timer.triggered.emit()
        QTest.qWait(20)
        assert panel_obj.property("cooldownTick") == 2
        assert calls.count(("refresh",)) == refresh_before + 1
        # Additional ticks must NOT spam refreshAgentRoutes.
        cooldown_timer.triggered.emit()
        QTest.qWait(20)
        assert calls.count(("refresh",)) == refresh_before + 1

        # Legacy GooglePanel controls remain visible in section 2 for verify_google_windows.py compatibility.
        assert window.findChild(QQuickItem, "setupGoogle") is not None
        assert window.findChild(QQuickItem, "enableHelium") is not None

        # Paid route without paidOptIn (gemini_paid) keeps enable switch disabled; opted-in openai_paid allows toggle.
        assert not visual_child(root_item, "enableRoute-gemini_paid").isEnabled()
        assert visual_child(root_item, "enableRoute-openai_paid").isEnabled()
        assert visual_child(root_item, "copySttKeyToAgentButton").isVisible()
        assert visual_child(root_item, "importLegacyGemini-gemini_free").isVisible()

        # Exercise key UI actions -> verify exact bridge slot calls.
        assert QMetaObject.invokeMethod(visual_child(root_item, "dismissAgentFallbackButton"), "click")
        assert QMetaObject.invokeMethod(visual_child(root_item, "resetCooldown-openai_sub"), "click")
        assert QMetaObject.invokeMethod(visual_child(root_item, "moveRouteDown-openai_sub"), "click")
        assert QMetaObject.invokeMethod(visual_child(root_item, "paidOptIn-gemini_paid"), "click")
        assert QMetaObject.invokeMethod(visual_child(root_item, "saveBudget-gemini_paid"), "click")
        assert QMetaObject.invokeMethod(visual_child(root_item, "copySttKeyToAgentButton"), "click")
        QTest.qWait(40)
        assert ("dismiss_fallback",) in calls
        assert ("reset_cooldown", "openai_sub") in calls
        assert ("move", "openai_sub", 1) in calls
        assert ("paid_policy", "gemini_paid", True, False) in calls
        assert ("budget", "gemini_paid", 10.0, "2027-03-31", 5.0) in calls
        assert ("copy_stt_key",) in calls

        # Saving a key enables the plan confirmation. Only confirmed keys can request a live generation.
        with_key = [dict(r) for r in sample_routing["routes"]]
        free = next(r for r in with_key if r["id"] == "gemini_free")
        free.update(hasCredential=True, freeTierConfirmed=False, status="tier_unconfirmed")
        bridge._publish(agentRouting={**sample_routing, "routes": with_key})
        QTest.qWait(30)
        confirm = visual_child(root_item, "confirmGeminiFreeTier")
        assert confirm.isVisible() and confirm.isEnabled() and QMetaObject.invokeMethod(confirm, "click")
        assert ("tier", True) in calls
        assert not visual_child(root_item, "generateTest-gemini_free").isEnabled()
        bridge._publish(agentRouting={**sample_routing, "routes": [
            dict(r, freeTierConfirmed=True, status="ready") if r is free else r for r in with_key
        ]})
        QTest.qWait(30)
        live = visual_child(root_item, "generateTest-gemini_free")
        assert live.isVisible() and live.isEnabled() and QMetaObject.invokeMethod(live, "click")
        assert calls.count(("generate", "gemini_free")) == 1

        # Switch to Activity tab (section 3) -> verify new route engine label, failover notice, Recent Runs, and Copy diagnostic JSON.
        commands_view.setProperty("section", 3)
        QTest.qWait(80)
        assert "Antigravity Sub" in visual_child(root_item, "lastRunSummary").property("text")
        notices_text = visual_child(root_item, "lastRunNotices").property("text")
        assert "1 failover" in notices_text and "rate_limited" in notices_text
        assert visual_child(root_item, "recentRunsCard").isVisible()
        for r_idx in range(3):
            assert visual_child(root_item, f"recentRunRow-{r_idx}").isVisible(), f"Missing recentRunRow-{r_idx}"
        assert visual_child(root_item, "recentRunFailover-0").isVisible()
        diag_btn = visual_child(root_item, "copyAgentDiagnostics")
        assert diag_btn is not None and diag_btn.isVisible() and diag_btn.isEnabled()
        assert QMetaObject.invokeMethod(diag_btn, "click")
        QTest.qWait(30)
        assert ("copy_diagnostics",) in calls
        assert diag_btn.property("text") == "Copied"
        assert "Diagnostic JSON copied" in visual_child(root_item, "taskTimingMessage").property("text")

        assert (ROOT / "ui/aurora/AgentRoutingPanel.qml").is_file()
        assert not errors, errors
        window.hide()
    finally:
        engine.deleteLater()
        app.sendPostedEvents(None, QEvent.Type.DeferredDelete)
        app.processEvents()
        bridge.close()
        qInstallMessageHandler(previous)
