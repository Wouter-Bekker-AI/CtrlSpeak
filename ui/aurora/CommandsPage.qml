import QtQuick
import QtQuick.Controls
import QtQuick.Window
import QtQuick.Layouts
import "components"

ScrollView {
    id: page
    objectName: "commandsView"
    property int section: 0
    property bool advancedOpen: false
    required property var backend
    readonly property var s: backend ? backend.state : ({})
    readonly property var c: s.commands || ({})
    readonly property var routing: (s && s.agentRouting && typeof s.agentRouting === "object") ? s.agentRouting : ({})
    readonly property bool hasAgentRouting: !!(routing.routes && routing.routes.length > 0)
    readonly property string routingModeLabel: String(routing.mode || "auto") === "pinned" ? "Pinned route" : "Auto (Ranked)"
    readonly property string activeRouteId: c.agentRouteId !== undefined ? String(c.agentRouteId || "") : String(routing.activeRoute || "")
    readonly property string activeRouteSummary: {
        if (!activeRouteId) return ""
        var rLabel = String(c.agentRouteLabel || routing.activeRouteLabel || "")
        var mLabel = String(c.agentModelLabel || routing.activeModelLabel || routing.activeModel || "")
        if (!rLabel) return ""
        return mLabel ? (rLabel + " · " + mLabel) : rLabel
    }
    readonly property string fallbackNotice: String(c.fallbackNotice || routing.fallbackNotice || "").trim()
    readonly property bool assistant: !!c.assistant
    readonly property bool askOnly: !!c.askOnly
    onAskOnlyChanged: if (!askOnly && request) request.clear()
    readonly property bool armed: c.enabled === true
    readonly property var keys: ["F8", "F9", "F10"]
    readonly property string selectedProvider: {
        // Explicit choices still matter when the selected engine is unavailable.
        // A previous Auto snapshot must never advertise a different engine.
        if (activeRouteId === "gemini_free" || activeRouteId === "gemini_paid") return "gemini"
        if (activeRouteId === "openai_sub" || activeRouteId === "openai_paid") return "openai"
        if (activeRouteId === "antigravity_sub") return "helium"
        if (configuredProvider !== "") return configuredProvider
        var eff = c.effectiveTaskProvider !== undefined ? c.effectiveTaskProvider : s.effectiveTaskProvider
        if (eff === "openai" || eff === "gemini" || eff === "helium") return eff
        if (openaiReady) return "openai"
        if (c.helium) return "helium"
        if (c.ai && c.ai.connected) return "gemini"
        return "openai"
    }
    readonly property string pace: s.taskPace || "balanced"
    readonly property string paceDetail: {
        if (selectedProvider !== "openai")
            return pace === "quick" ? "Short pointer movements." : pace === "precise"
                    ? "Slower pointer for following along." : "Standard pointer movement."
        return pace === "quick" ? "Faster pointer and smaller overviews. Fine print may need a closer look."
             : pace === "precise" ? "Slower pointer and larger overviews for more detail. May use more tokens."
             : "Standard pointer speed and image detail. Choose Quick for smaller images."
    }
    readonly property string selectedModel: c.taskModel || s.taskModel || "gpt-6.1-terra"
    readonly property var taskModels: (c.taskModels && c.taskModels.length)
                                      ? c.taskModels
                                      : ((s.taskModels && s.taskModels.length)
                                         ? s.taskModels
                                         : ["gpt-6.1-terra", "gpt-6.2-sol", "gpt-6.3-astra"])
    readonly property bool openaiReady: c.openaiTasksReady === undefined ? !!s.openaiTasksReady : !!c.openaiTasksReady
    readonly property string approvalMode: {
        var raw = String(s.assistantApprovalMode || c.approvalMode || "dangerous").toLowerCase()
        return (raw === "none" || raw === "always" || raw === "dangerous") ? raw : "dangerous"
    }
    readonly property string approvalModeDetail: approvalMode === "none"
        ? "Run without asking. Credential guards and Esc stop stay active."
        : approvalMode === "always"
        ? "Ask before each desktop input step."
        : "Ask only for risky, unrequested, or consequential actions."
    readonly property string geminiScope: {
        var raw = String(c.geminiScope || s.assistantGeminiScope || (c.vision === false ? "text" : "desktop")).toLowerCase()
        if (raw === "all" || raw === "desktop") return "desktop"
        if (raw === "window") return "window"
        if (raw === "text") return "text"
        return "desktop"
    }
    readonly property bool geminiReady: !!(c.ai && c.ai.connected)
    readonly property bool geminiConfigured: geminiReady || (routing.routes || []).some(function(r) {
        return (r.id === "gemini_free" || r.id === "gemini_paid") && r.hasCredential
    })
    readonly property bool heliumReady: !!c.helium
    readonly property var agentBarHotkeyChoices: (s.agentBarHotkeyChoices && s.agentBarHotkeyChoices.length)
                                                 ? s.agentBarHotkeyChoices
                                                 : [
                                                     {id: "ctrl+space", label: "Ctrl + Space"},
                                                     {id: "alt+space", label: "Alt + Space"},
                                                     {id: "f8", label: "F8"},
                                                     {id: "f9", label: "F9"},
                                                     {id: "f10", label: "F10"},
                                                     {id: "", label: "Off"}
                                                   ]
    readonly property string agentBarHotkey: s.agentBarHotkey !== undefined ? String(s.agentBarHotkey) : "ctrl+space"
    readonly property string agentBarHotkeyLabel: {
        for (var i = 0; i < agentBarHotkeyChoices.length; ++i) {
            if (agentBarHotkeyChoices[i].id === agentBarHotkey)
                return agentBarHotkeyChoices[i].label
        }
        return agentBarHotkey ? agentBarHotkey.toUpperCase() : "Off"
    }
    readonly property bool available: s.commandsSupported === true && s.clientEnabled === true
    readonly property string configuredProvider: c.taskProvider !== undefined ? String(c.taskProvider || "") : String(s.taskProvider || "")
    readonly property bool engineReady: hasAgentRouting && c.agentRouteId !== undefined
                                          ? activeRouteId.length > 0
                                          : selectedProvider === "openai" ? openaiReady
                                          : selectedProvider === "helium" ? heliumReady : geminiReady
    readonly property bool restoring: !!s.heliumSaved && !!s.googleBusy
    readonly property bool canArmTasks: engineReady && !(restoring && (configuredProvider === "" || configuredProvider === "helium"))
    readonly property string engineName: selectedProvider === "openai" ? "OpenAI Vision" : selectedProvider === "helium" ? "Helium" : "Gemini"
    readonly property string readyBadgeText: {
        if (!s.commandsSupported) return "Desktop control requires Windows"
        if (!s.clientEnabled) return "Start the client in System"
        if (restoring && !canArmTasks) return "Checking your Helium sign-in…"
        var hasReadyRoute = activeRouteId.length > 0 && activeRouteSummary.length > 0
        var label = hasReadyRoute ? activeRouteSummary : engineName
        if (c.tasks && (engineReady || hasReadyRoute)) return label + "  ·  Autonomous tasks on"
        if (assistant) return "Local controls  ·  Hold " + (c.key || "f8").toUpperCase() + " to speak"
        if (engineReady || hasReadyRoute) return label + " is ready"
        return "Local commands available"
    }
    readonly property string scopeDescription: {
        if (!s.commandsSupported) return "You can still create workflows and practice commands below."
        if (!s.clientEnabled) return "Start the desktop client to use screen controls and voice commands."
        if (restoring && !canArmTasks) return "Checking Helium. Commands are available while you wait."
        if (!engineReady && !activeRouteId) {
            if ((routing.routes || []).some(function(r) { return r.id === "gemini_free" && r.enabled && r.status === "tier_unconfirmed" }))
                return "Check your project in Google AI Studio, then confirm Free Tier under AI Providers to use Gemini Free."
            if (selectedProvider === "helium") return s.heliumSaved
                    ? "Start assistant to reconnect your saved Helium account." : "Sign in and enable Helium under AI Providers."
            if (selectedProvider === "gemini") return "Start assistant and activate your Gemini key under AI Providers."
            return configuredProvider === "" ? "Sign in to Codex or Antigravity, or configure an API key under AI Providers." : "Configure your OpenAI key under AI Providers to enable this engine."
        }
        if (selectedProvider === "openai") return "Vision tasks share all screens with OpenAI. API charges may apply."
        if (selectedProvider === "helium") return "Helium uses your Antigravity quota and receives text and control labels only."
        if (geminiScope === "desktop") return "Gemini receives images of all screens and screen text. API charges may apply."
        if (geminiScope === "window") return "Gemini receives an image of the active window and screen text. API charges may apply."
        return "Gemini receives screen text, including local OCR and window titles. No images. API charges may apply."
    }

    component EngineChoice: GlassButton {
        required property string engine
        Layout.fillWidth: true
        Layout.minimumWidth: 88
        Layout.preferredWidth: 1
        implicitHeight: 35
        font.pixelSize: 12
        leftPadding: 6; rightPadding: 6; topPadding: 4; bottomPadding: 4
        primary: page.configuredProvider === engine
        Accessible.role: Accessible.RadioButton
        Accessible.checked: primary
        enabled: page.s.commandsSupported === true && !page.c.busy
        onClicked: page.backend.setTaskProvider(engine)
    }

    component SharingChoice: GlassButton {
        required property string scope
        primary: page.geminiScope === scope
        Layout.fillWidth: true
        Layout.preferredWidth: 1
        Layout.minimumWidth: 100
        implicitHeight: 34
        font.pixelSize: 12
        leftPadding: 5; rightPadding: 5; topPadding: 4; bottomPadding: 4
        Accessible.role: Accessible.RadioButton
        Accessible.name: "Gemini screen sharing · " + text
        Accessible.checked: primary
        enabled: !page.c.busy || scope === "text" || (scope === "window" && page.geminiScope === "desktop")
        onClicked: page.backend.setGeminiScope(scope)
    }

    component ApprovalChoice: AbstractButton {
        id: approvalChoice
        required property string option
        property bool selected: page.approvalMode === option
        width: parent.width / 3
        height: parent.height
        hoverEnabled: true
        focusPolicy: Qt.StrongFocus
        Accessible.role: Accessible.RadioButton
        Accessible.name: text + " action approval"
        Accessible.checked: selected
        enabled: page.s.commandsSupported === true && !page.c.busy
        onClicked: if (page.backend && typeof page.backend.setAssistantApprovalMode === "function") page.backend.setAssistantApprovalMode(option)
        contentItem: Text {
            text: approvalChoice.text
            color: approvalChoice.selected ? "#174EA6" : approvalChoice.hovered ? Theme.accent : "#4B6189"
            font.pixelSize: 12
            font.weight: approvalChoice.selected ? Font.Bold : Font.Medium
            verticalAlignment: Text.AlignVCenter
            horizontalAlignment: Text.AlignHCenter
        }
        background: Rectangle {
            radius: 9
            color: approvalChoice.hovered && !approvalChoice.selected ? "#9EFFFFFF" : "transparent"
            border.width: approvalChoice.visualFocus ? 2 : 0; border.color: "#184993"
        }
    }

    component PaceChoice: AbstractButton {
        id: choice
        required property string option
        property bool selected: page.pace === option
        width: parent.width / 3
        height: parent.height
        hoverEnabled: true
        focusPolicy: Qt.StrongFocus
        Accessible.role: Accessible.RadioButton
        Accessible.name: text + " task pace"
        Accessible.checked: selected
        Accessible.description: selected ? page.paceDetail : ""
        enabled: page.s.commandsSupported === true && !page.c.busy
        onClicked: page.backend.setTaskPace(option)
        contentItem: Text {
            text: choice.text
            color: choice.selected ? "#174EA6" : choice.hovered ? Theme.accent : "#4B6189"
            font.pixelSize: 12
            font.weight: choice.selected ? Font.Bold : Font.Medium
            verticalAlignment: Text.AlignVCenter
            horizontalAlignment: Text.AlignHCenter
        }
        background: Rectangle {
            radius: 9
            color: choice.hovered && !choice.selected ? "#9EFFFFFF" : "transparent"
            border.width: choice.visualFocus ? 2 : 0; border.color: "#184993"
        }
    }

    onSectionChanged: if (contentItem) contentItem.contentY = 0
    clip: true
    implicitWidth: 0
    contentWidth: availableWidth
    ScrollBar.horizontal.policy: ScrollBar.AlwaysOff

    // Keep keyboard navigation visible on shorter displays, including the
    // advanced controls and the sign-in row below the fold.
    function revealFocusedControl() {
        const owner = page.Window.window
        const focused = owner ? owner.activeFocusItem : null
        let item = focused
        while (item && item !== controlsColumn) item = item.parent
        if (!item || !focused.visible) return
        const viewport = page.contentItem
        const y = focused.mapToItem(viewport, 0, 0).y
        const offset = y < 7 ? y - 7 : Math.max(0, y + focused.height + 7 - viewport.height)
        if (offset !== 0) viewport.contentY = Math.max(0, Math.min(
                viewport.contentHeight - viewport.height, viewport.contentY + offset))
    }
    Connections {
        target: page.Window.window
        function onActiveFocusItemChanged() { page.revealFocusedControl() }
    }

    function configure(enabled, actions, read, key) {
        backend.setCommands(enabled, actions, read, key || c.key || "f8")
    }
    function hotkeyIndex() {
        for (var i = 0; i < agentBarHotkeyChoices.length; ++i) {
            if (agentBarHotkeyChoices[i].id === agentBarHotkey) return i
        }
        return 0
    }
    function openAgentBar() {
        if (!backend) return
        if (typeof backend.openAgentBar === "function") backend.openAgentBar()
        else if (typeof backend.action === "function") backend.action("openAgentBar")
    }
    function submitPrompt() {
        var text = request.text.trim()
        if (!text.length || !backend) return
        var started = false
        if (page.assistant) {
            started = backend.runAssistantText(request.text)
        } else if (typeof backend.runAgentPrompt === "function") {
            started = backend.runAgentPrompt(request.text)
        }
        if (started) request.clear()
    }
    function stopActive() {
        if (backend && typeof backend.stopAgent === "function") backend.stopAgent()
        else if (backend) backend.stopCommand()
    }

    ColumnLayout {
        id: controlsColumn
        width: page.availableWidth - 12
        spacing: 12

        RowLayout {
            Layout.fillWidth: true
            spacing: 10
            ColumnLayout {
                Layout.fillWidth: true; Layout.minimumWidth: 0; Layout.preferredWidth: 1
                spacing: 3
                Label { text: "Desktop Agent"; font.pixelSize: 27; font.bold: true; color: Theme.text }
                Label {
                    Layout.fillWidth: true
                    text: page.assistant
                          ? (page.c.phase === "listening" ? "Listening · Press Esc to stop."
                             : page.c.busy ? "Press Esc to interrupt. You can edit your next request below."
                             : (page.agentBarHotkey
                                ? "Press " + page.agentBarHotkeyLabel + " anywhere to ask, or type below. Esc stops."
                                : "Ask from the floating bar or type below. Esc stops."))
                          : "Type a request or use the floating bar from any app."
                    color: Theme.muted; wrapMode: Text.Wrap; font.pixelSize: 13; textFormat: Text.PlainText
                }
            }
            GlassButton {
                objectName: "toggleCommands"
                visible: !page.assistant
                text: page.armed ? "Turn off" : "Commands only"
                primary: false
                implicitHeight: 36
                enabled: page.armed || (page.s.commandsSupported === true && page.s.clientEnabled === true)
                onClicked: page.configure(!page.armed, false, false)
            }
            GlassButton {
                objectName: "startAssistant"
                text: page.assistant ? "Stop assistant" : "Start assistant"
                implicitHeight: 36
                enabled: page.assistant || (page.s.commandsSupported === true && !!page.s.clientEnabled && !page.c.busy)
                primary: !page.assistant
                danger: page.assistant
                onClicked: page.backend.setAssistant(!page.assistant)
            }
        }

        GlassTabs {
            objectName: "agentTabs"
            Layout.fillWidth: true
            entries: [
                {label: "Controls", icon: "agent-controls"},
                {label: "Workflows", icon: "agent-flow"},
                {label: "AI Providers", icon: "agent-ai"},
                {label: "Activity", icon: "agent-activity"}
            ]
            current: page.section
            onSelected: function(index) { page.section = index }
        }

        GlassCard {
            objectName: "agentWorkspace"
            visible: page.section === 0
            Layout.fillWidth: true
            implicitHeight: heroCol.implicitHeight + 36
            tint: "#E7EEFF"
            clip: true

            Image {
                anchors.right: parent.right
                anchors.rightMargin: 5
                y: -18
                width: parent.width * .79
                height: parent.height + 26
                source: "../../assets/aurora/ribbon-loop.png"
                fillMode: Image.Stretch
                opacity: page.c.busy ? .62 : .39
                smooth: true
                Accessible.ignored: true
                Behavior on opacity { enabled: !Theme.reducedMotion; NumberAnimation { duration: 220 } }
                SequentialAnimation on scale {
                    loops: Animation.Infinite
                    running: !!page.c.busy && !Theme.reducedMotion && page.visible && !!page.Window.window && page.Window.window.visible
                    NumberAnimation { from: 1; to: 1.055; duration: 2000; easing.type: Easing.InOutSine }
                    NumberAnimation { to: 1; duration: 2000; easing.type: Easing.InOutSine }
                }
            }
            ColumnLayout {
                id: heroCol
                anchors.fill: parent
                anchors.margins: 18
                spacing: 13

                RowLayout {
                    Layout.fillWidth: true
                    spacing: 12
                    AssistantOrb {
                        pulsing: !!page.c.busy && !Theme.reducedMotion
                        listening: page.c.phase === "listening"
                        level: Number(page.c.level || 0)
                        Layout.preferredWidth: 50
                        Layout.preferredHeight: 50
                    }
                    ColumnLayout {
                        Layout.fillWidth: true
                        Layout.minimumWidth: 0
                        spacing: 3
                        Label {
                            objectName: "agentStatusHeading"
                            Layout.fillWidth: true
                            text: page.c.phase === "listening" ? "Listening…"
                                : page.c.busy ? (page.c.title || "Working…")
                                : page.askOnly ? "Ask only · You control your apps"
                                : page.c.guideActive ? "Guide · You make each change"
                                : page.c.awaitingReply ? "A question for you"
                                : page.c.pausedTask ? "Task paused"
                                : page.c.persistentCard ? "Assistant reply"
                                : page.assistant ? "How can I help?" : "Ask about your screen"
                            textFormat: Text.PlainText
                            color: Theme.text; font.bold: true; font.pixelSize: 19
                            elide: Text.ElideRight
                        }
                        Label {
                            objectName: "openaiKeyStatusBadge"
                            Layout.fillWidth: true
                            textFormat: Text.PlainText
                            text: page.askOnly && !page.c.busy ? page.c.askNotice || "Questions share the current screen with your engine. No clicks or typing."
                                  : (page.c.busy || page.c.persistentCard) && page.c.message ? page.c.message : page.readyBadgeText
                            wrapMode: Text.Wrap
                            maximumLineCount: page.c.persistentCard && !page.c.busy ? 4 : 2
                            color: page.engineReady && !page.c.busy ? "#0A6255" : "#354B78"
                            font.weight: Font.Medium
                            font.pixelSize: 12
                            elide: Text.ElideRight
                        }
                    }
                    GlassButton {
                        objectName: "openAgentBarButton"
                        primary: true
                        implicitHeight: 41
                        Layout.minimumWidth: implicitWidth
                        enabled: page.available && !page.c.busy
                        text: page.c.guideActive && !page.c.busy ? "Open guide" : page.c.persistentCard && !page.c.busy ? "Open conversation" : page.agentBarHotkey
                              ? "Open Agent Bar  ·  " + page.agentBarHotkeyLabel.replace(/\s*\+\s*/g, "+")
                              : "Open Agent Bar"
                        onClicked: page.openAgentBar()
                    }
                }

                Rectangle {
                    Layout.fillWidth: true
                    implicitHeight: 56
                    radius: 15
                    color: "#FEFFFFFF"
                    border.width: request.activeFocus ? 2 : 1
                    border.color: request.activeFocus ? "#2862EB" : "#B9C9F2"
                    Behavior on border.color { enabled: !Theme.reducedMotion; ColorAnimation { duration: 100 } }
                    RowLayout {
                        anchors.fill: parent
                        anchors.margins: 7
                        spacing: 7
                        GlassButton {
                            objectName: "askOnlyButton"
                            visible: !page.c.guideActive && page.assistant && (page.askOnly || !!page.c.tasks)
                            enabled: !page.c.busy
                            text: page.askOnly ? "End Ask" : "Ask only"
                            implicitHeight: 40
                            implicitWidth: 92
                            Accessible.name: page.askOnly ? "End Ask only and clear the draft" : "Ask only, no clicks or typing"
                            onClicked: {
                                if (page.backend.setAskOnly(!page.askOnly)) request.forceActiveFocus()
                            }
                        }
                        TextField {
                            id: request
                            objectName: "assistantText"
                            Layout.fillWidth: true
                            Layout.minimumWidth: 0
                            Layout.fillHeight: true
                            maximumLength: 600
                            selectByMouse: true
                            leftPadding: 10
                            background: null
                            placeholderText: page.askOnly ? "Ask about your screen…" : page.c.guideActive ? "Ask about this step…" : page.c.awaitingReply ? "Answer the question…" : page.c.pausedTask
                                             ? "Continue or change direction…" : "Describe a task or ask a question…"
                            Accessible.name: "Assistant request"
                            placeholderTextColor: "#617199"
                            color: Theme.text
                            font.pixelSize: 15
                            onAccepted: if (execute.enabled && execute.visible) execute.clicked()
                        }
                        GlassButton {
                            id: execute
                            objectName: "runAssistantText"
                            text: page.askOnly || page.c.guideActive ? "Ask" : page.c.awaitingReply ? "Reply" : page.c.pausedTask ? "Continue" : "Run"
                            primary: true
                            implicitHeight: 40
                            implicitWidth: page.c.pausedTask ? 106 : 80
                            visible: !page.c.busy
                            enabled: !page.c.busy && request.text.trim().length > 0 && (page.assistant || page.available)
                            onClicked: page.submitPrompt()
                        }
                        GlassButton {
                            visible: !!page.c.busy
                            objectName: "stopAssistantTask"
                            text: "Stop  ·  Esc"
                            danger: true
                            implicitHeight: 40
                            onClicked: page.stopActive()
                        }
                    }
                }

                RowLayout {
                    Layout.fillWidth: true
                    spacing: 8
                    Repeater {
                        model: [
                            {title: "Explain this screen", icon: "agent-chat", draft: "Explain what I’m looking at without changing anything."},
                            {title: "Guide me", icon: "agent-focus", draft: "Guide me through "},
                            {title: "Arrange windows", icon: "agent-tiles", draft: "Move this window to the left half of the screen."}
                        ]
                        Button {
                            id: example
                            required property var modelData
                            required property int index
                            objectName: "agentExample" + index
                            text: modelData.title
                            enabled: !page.c.busy && !page.c.guideActive && (!page.askOnly || index === 0) && request.text.trim().length === 0
                            implicitHeight: 33
                            implicitWidth: exampleRow.implicitWidth + 24
                            hoverEnabled: true
                            focusPolicy: Qt.StrongFocus
                            Accessible.name: "Draft example. " + text
                            Accessible.description: "Puts the example in the request field for you to edit."
                            onClicked: {
                                request.text = modelData.draft
                                request.cursorPosition = request.text.length
                                request.forceActiveFocus()
                            }
                            background: Rectangle {
                                radius: 16
                                color: example.hovered && example.enabled ? "white" : "#DEFCFDFF"
                                border.color: example.visualFocus ? Theme.accent : "#C5D2F3"
                                border.width: example.visualFocus ? 2 : 1
                            }
                            contentItem: Item {
                                Row {
                                    id: exampleRow
                                    anchors.centerIn: parent; spacing: 6
                                    Image {
                                        source: "../../assets/aurora/" + example.modelData.icon + ".svg"
                                        width: 16; height: 16; sourceSize: Qt.size(32,32)
                                        anchors.verticalCenter: parent.verticalCenter
                                        Accessible.ignored: true
                                    }
                                    Text {
                                        text: example.text; color: example.enabled ? "#263C71" : Theme.muted
                                        font.pixelSize: 12; font.family: Theme.fontFamily; font.weight: Font.Medium
                                        anchors.verticalCenter: parent.verticalCenter
                                    }
                                }
                            }
                        }
                    }
                    Item { Layout.fillWidth: true }
                    Label {
                        visible: page.width > 840 && request.text.length > 0
                        text: request.text.length + " / 600"
                        color: Theme.muted; font.pixelSize: 11
                    }
                }
                Label {
                    Layout.fillWidth: true; wrapMode: Text.Wrap; textFormat: Text.PlainText
                    visible: !!page.s.commandError; text: page.s.commandError || ""
                    color: Theme.error; font.pixelSize: 12
                }
                Rectangle {
                    objectName: "commandsFallbackBadge"
                    visible: page.fallbackNotice.length > 0
                    Layout.fillWidth: true
                    implicitHeight: Math.ceil(cmdFallbackRow.implicitHeight) + 12
                    radius: 11
                    color: "#FFF6E5"
                    border.width: 1
                    border.color: "#E8BA6B"
                    RowLayout {
                        id: cmdFallbackRow
                        anchors.left: parent.left
                        anchors.right: parent.right
                        anchors.verticalCenter: parent.verticalCenter
                        anchors.leftMargin: 10
                        anchors.rightMargin: 8
                        spacing: 8
                        Label {
                            text: "FAILOVER"
                            font.pixelSize: 10; font.bold: true; color: "#8A4F04"
                        }
                        Label {
                            Layout.fillWidth: true; Layout.minimumWidth: 0
                            wrapMode: Text.Wrap; textFormat: Text.PlainText
                            font.pixelSize: 12; color: "#6B3C04"
                            text: page.fallbackNotice
                        }
                        GlassButton {
                            text: "AI Providers"
                            implicitHeight: 26
                            leftPadding: 8; rightPadding: 8; topPadding: 2; bottomPadding: 2
                            onClicked: page.section = 2
                        }
                    }
                }
            }
        }

        GlassCard {
            objectName: "agentSettings"
            Layout.fillWidth: true
            visible: page.section === 0
            tint: "#FAFBFF"
            implicitHeight: settingsCol.implicitHeight + 30

            ColumnLayout {
                id: settingsCol
                anchors.fill: parent
                anchors.margins: 15
                spacing: 12

                RowLayout {
                    Layout.fillWidth: true
                    spacing: 15
                    GlassSwitch {
                        objectName: "desktopTasks"
                        text: "Autonomous tasks"
                        font.weight: Font.DemiBold
                        font.pixelSize: 14
                        checked: !!page.c.tasks
                        enabled: !!page.c.tasks || (page.available && !page.c.busy && page.canArmTasks)
                        onClicked: {
                            if (checked && !page.assistant)
                                page.backend.setAssistant(true)
                            else page.backend.setDesktopTasks(checked)
                        }
                    }
                    Label {
                        text: page.c.tasks ? "ON" : "OFF"
                        color: page.c.tasks ? Theme.success : Theme.muted
                        font.pixelSize: 11; font.bold: true
                    }
                    Item { Layout.fillWidth: true }
                    GlassSwitch {
                        objectName: "assistantAutoEnableCheck"
                        checked: !!page.s.assistantAutoEnable
                        enabled: page.s.commandsSupported === true && !page.c.busy
                        text: "Ready on startup"
                        onClicked: page.backend.setAssistantAutoEnable(checked)
                    }
                }
                RowLayout {
                    Layout.fillWidth: true
                    spacing: 12
                    GlassSwitch {
                        objectName: "assistantStartListeningCheck"
                        checked: page.s.assistantStartListening !== undefined ? !!page.s.assistantStartListening : true
                        enabled: page.s.commandsSupported === true && !page.c.busy
                        text: "Open Agent Bar & listen on startup"
                        onClicked: if (typeof page.backend.setAssistantStartListening === "function") page.backend.setAssistantStartListening(checked)
                    }
                    Item { Layout.fillWidth: true }
                }
                RowLayout {
                    objectName: "assistantApprovalModeRow"
                    Layout.fillWidth: true
                    spacing: 10
                    Label { text: "Approvals"; Layout.preferredWidth: 65; color: Theme.text; font.pixelSize: 12; font.weight: Font.DemiBold }
                    Rectangle {
                        Layout.preferredWidth: 336
                        implicitHeight: 36
                        radius: 12
                        color: "#E4ECFE"
                        border.color: "#CBD8FA"
                        Rectangle {
                            x: 3 + (page.approvalMode === "none" ? 0 : page.approvalMode === "always" ? 2 : 1) * ((parent.width - 6) / 3)
                            y: 3
                            width: (parent.width - 6) / 3
                            height: parent.height - 6
                            radius: 9
                            color: "#FFFFFF"
                            border.color: "#C4D6FB"
                            Behavior on x { enabled: !Theme.reducedMotion; NumberAnimation { duration: 150; easing.type: Easing.OutCubic } }
                        }
                        Row {
                            anchors.fill: parent; anchors.margins: 3
                            ApprovalChoice { objectName: "approvalModeNone"; option: "none"; text: "No approval" }
                            ApprovalChoice { objectName: "approvalModeDangerous"; option: "dangerous"; text: "Dangerous only" }
                            ApprovalChoice { objectName: "approvalModeAlways"; option: "always"; text: "Every action" }
                        }
                    }
                    Label {
                        objectName: "assistantApprovalModeDetail"
                        Layout.fillWidth: true
                        Layout.minimumWidth: 0
                        wrapMode: Text.Wrap
                        color: Theme.muted
                        font.pixelSize: 12
                        text: page.approvalModeDetail
                    }
                }
                RowLayout {
                    Layout.fillWidth: true
                    spacing: 9
                    Image {
                        Layout.preferredWidth: 18
                        Layout.preferredHeight: 18
                        sourceSize: Qt.size(36, 36)
                        source: page.c.tasks && (page.selectedProvider === "openai" || (page.selectedProvider === "gemini" && page.c.vision))
                                ? "../../assets/aurora/agent-display.svg" : "../../assets/aurora/agent-lock.svg"
                        Accessible.ignored: true
                    }
                    Label {
                        objectName: "agentScopeLabel"
                        Layout.fillWidth: true
                        Layout.minimumWidth: 0
                        text: page.scopeDescription
                        wrapMode: Text.Wrap
                        color: "#46577D"; font.pixelSize: 12
                    }
                    GlassButton {
                        objectName: "openSystemForOpenai"
                        visible: page.s.commandsSupported === true && (!page.s.clientEnabled || !page.canArmTasks)
                        enabled: !page.c.busy
                        text: !page.s.clientEnabled ? "Open System" : page.selectedProvider === "openai"
                                ? "Set up AI Providers" : "Open AI Providers"
                        implicitHeight: 32
                        onClicked: {
                            if (!page.s.clientEnabled)
                                page.backend.action("openSystem")
                            else page.section = 2
                        }
                    }
                }

                Rectangle { Layout.fillWidth: true; implicitHeight: 1; color: "#DFE6F8" }
                RowLayout {
                    objectName: "visionOptIn"
                    visible: page.assistant && (page.geminiConfigured || page.selectedProvider === "gemini" || page.c.vision)
                    Layout.fillWidth: true
                    spacing: 7
                    ColumnLayout {
                        Layout.fillWidth: true
                        Layout.minimumWidth: 115
                        spacing: 2
                        Label { text: "Gemini screen sharing"; color: Theme.text; font.pixelSize: 12; font.weight: Font.DemiBold }
                        Label { text: "This session · Both Gemini API routes"; wrapMode: Text.Wrap; Layout.fillWidth: true; color: Theme.muted; font.pixelSize: 11 }
                    }
                    SharingChoice { objectName: "geminiText"; scope: "text"; text: "Text only" }
                    SharingChoice { objectName: "geminiWindow"; scope: "window"; text: "Active window" }
                    SharingChoice { objectName: "geminiDesktop"; scope: "desktop"; text: "All screens" }
                }
                RowLayout {
                    objectName: "agentRoutingOverviewRow"
                    visible: page.hasAgentRouting
                    Layout.fillWidth: true
                    spacing: 8
                    Label { text: "Routing"; Layout.preferredWidth: 65; color: Theme.text; font.pixelSize: 12; font.weight: Font.DemiBold }
                    Rectangle {
                        objectName: "commandsActiveRoutingPill"
                        Layout.fillWidth: true
                        implicitHeight: 34
                        radius: 10
                        color: page.activeRouteId ? "#EAF5F0" : "#F0F3FA"
                        border.width: 1
                        border.color: page.activeRouteId ? "#B3E2CE" : "#D3DCF2"
                        RowLayout {
                            anchors.fill: parent
                            anchors.leftMargin: 10
                            anchors.rightMargin: 10
                            spacing: 7
                            Rectangle {
                                width: 8; height: 8; radius: 4
                                color: page.activeRouteId ? Theme.success : Theme.warning
                            }
                            Label {
                                Layout.fillWidth: true
                                Layout.minimumWidth: 0
                                elide: Text.ElideRight
                                textFormat: Text.PlainText
                                font.pixelSize: 12
                                font.weight: Font.DemiBold
                                color: page.activeRouteId ? "#0B644D" : Theme.muted
                                text: page.activeRouteSummary
                                      ? (page.routingModeLabel + "  ·  " + page.activeRouteSummary)
                                      : (page.routingModeLabel + "  ·  No route ready")
                            }
                        }
                    }
                    GlassButton {
                        objectName: "configureAiProvidersButton"
                        text: "Configure AI Providers →"
                        implicitHeight: 34
                        leftPadding: 12; rightPadding: 12
                        onClicked: page.section = 2
                    }
                }
                RowLayout {
                    visible: !page.hasAgentRouting
                    Layout.fillWidth: true
                    spacing: 7
                    Label { text: "Engine"; Layout.preferredWidth: 65; color: Theme.text; font.pixelSize: 12; font.weight: Font.DemiBold }
                    EngineChoice { objectName: "providerAuto"; engine: ""; text: "Auto" }
                    EngineChoice { objectName: "providerOpenai"; engine: "openai"; text: "OpenAI Vision" }
                    EngineChoice { objectName: "providerHelium"; engine: "helium"; text: "Helium" }
                    EngineChoice { objectName: "providerGemini"; engine: "gemini"; text: "Gemini" }
                }
                RowLayout {
                    Layout.fillWidth: true
                    spacing: 8
                    Label { text: "Model"; Layout.preferredWidth: 64; color: Theme.text; font.pixelSize: 12; font.weight: Font.DemiBold }
                    GlassComboBox {
                        id: modelSelector
                        objectName: "taskModelSelector"
                        Accessible.name: "OpenAI model"
                        Layout.fillWidth: true
                        Layout.preferredWidth: 150
                        implicitHeight: 36
                        model: page.taskModels
                        enabled: page.s.commandsSupported === true && !page.c.busy && page.selectedProvider === "openai"
                        visible: !page.hasAgentRouting && page.selectedProvider === "openai"
                        currentIndex: Math.max(0, page.taskModels.indexOf(page.selectedModel))
                        onActivated: page.backend.setTaskModel(page.taskModels[currentIndex])
                    }
                    Label {
                        visible: !modelSelector.visible
                        Layout.fillWidth: true; Layout.preferredWidth: 150
                        elide: Text.ElideRight
                        textFormat: Text.PlainText
                        text: page.hasAgentRouting
                              ? (page.activeRouteSummary || "Managed per route under AI Providers")
                              : (page.selectedProvider === "helium" ? "Helium via Antigravity" : "Gemini 3.5 Flash-Lite")
                        font.pixelSize: 12; color: Theme.muted
                    }
                    Image {
                        Layout.preferredWidth: 19; Layout.preferredHeight: 19; Layout.leftMargin: 16
                        source: "../../assets/aurora/agent-hotkey.svg"
                        sourceSize: Qt.size(38, 38); Accessible.ignored: true
                    }
                    Label { text: "Agent Bar"; color: Theme.text; font.pixelSize: 12; font.weight: Font.DemiBold }
                    GlassComboBox {
                        id: hotkeySelector
                        objectName: "agentBarHotkeySelector"
                        Accessible.name: "Open Agent Bar shortcut"
                        Layout.preferredWidth: 146
                        implicitHeight: 36
                        model: page.agentBarHotkeyChoices
                        textRole: "label"
                        enabled: page.s.commandsSupported === true && !page.c.busy
                        currentIndex: page.hotkeyIndex()
                        onActivated: page.backend.setAgentBarHotkey(page.agentBarHotkeyChoices[currentIndex].id)
                    }
                }

                RowLayout {
                    Layout.fillWidth: true; spacing: 8
                    Label {
                        text: "Pace"; color: Theme.text
                        Layout.preferredWidth: 65; font.pixelSize: 12; font.weight: Font.DemiBold
                    }
                    Rectangle {
                        Layout.fillWidth: true
                        Layout.preferredWidth: 280
                        Layout.maximumWidth: 320
                        Layout.minimumWidth: 238
                        implicitHeight: 40; radius: 12; color: "#E5EEFF"
                        opacity: page.c.busy ? .68 : 1
                        Item {
                            anchors.fill: parent; anchors.margins: 3
                            Rectangle {
                                x: page.pace === "quick" ? 0 : page.pace === "precise" ? 2 * width : width
                                width: parent.width / 3; height: parent.height
                                radius: 10; color: "#FFFFFF"; border.color: "#C0D2FC"
                                Behavior on x {
                                    enabled: !Theme.reducedMotion
                                    NumberAnimation { duration: 160; easing.type: Easing.OutCubic }
                                }
                            }
                            Row {
                                anchors.fill: parent
                                PaceChoice { option: "quick"; text: "Quick"; objectName: "paceQuick" }
                                PaceChoice { option: "balanced"; text: "Balanced"; objectName: "paceBalanced" }
                                PaceChoice { option: "precise"; text: "Precise"; objectName: "pacePrecise" }
                            }
                        }
                    }
                    Label {
                        objectName: "paceExplanation"
                        text: page.paceDetail
                        Layout.fillWidth: true; Layout.preferredWidth: 420; Layout.minimumWidth: 0
                        Layout.leftMargin: 5; color: "#46577D"
                        wrapMode: Text.Wrap; font.pixelSize: 12
                    }
                }
            }
        }

        GlassCard {
            visible: page.section === 0
            objectName: "agentConversationSettings"
            Layout.fillWidth: true
            implicitHeight: conversationRow.implicitHeight + 26
            tint: "#F3FAFF"
            RowLayout {
                id: conversationRow
                anchors.fill: parent
                anchors.leftMargin: 15; anchors.rightMargin: 15
                anchors.topMargin: 13; anchors.bottomMargin: 13
                spacing: 16
                ColumnLayout {
                    Layout.fillWidth: true; Layout.preferredWidth: 1; Layout.minimumWidth: 0
                    spacing: 3
                    GlassSwitch {
                        objectName: "voiceFollowupSwitch"
                        text: "Voice follow-ups"
                        Accessible.description: followupDescription.text
                        font.pixelSize: 13; font.weight: Font.DemiBold
                        checked: !!page.s.assistantVoiceFollowups
                        enabled: page.s.commandsSupported === true
                        onClicked: page.backend.setAssistantVoiceFollowups(checked)
                    }
                    Label {
                        id: followupDescription
                        Layout.fillWidth: true; Layout.minimumWidth: 0
                        wrapMode: Text.Wrap; font.pixelSize: 12; color: "#46577D"
                        text: "After a spoken question, the mic listens for 12 seconds. Your speech route and any API charges still apply."
                    }
                }
                Rectangle { width: 1; color: "#D2E2F9"; Layout.fillHeight: true }
                ColumnLayout {
                    Layout.fillWidth: true; Layout.preferredWidth: 1; Layout.minimumWidth: 0
                    spacing: 3
                    GlassSwitch {
                        objectName: "speakRepliesSwitch"
                        text: "Read answers aloud"
                        Accessible.description: speechDescription.text
                        font.pixelSize: 13; font.weight: Font.DemiBold
                        checked: !!page.s.assistantSpeakReplies
                        enabled: page.s.commandsSupported === true
                        onClicked: page.backend.setAssistantSpeakReplies(checked)
                    }
                    Label {
                        id: speechDescription
                        Layout.fillWidth: true; Layout.minimumWidth: 0
                        wrapMode: Text.Wrap; font.pixelSize: 12; color: "#46577D"
                        text: "Use a local Windows voice for short answers to spoken requests. Others nearby can hear. Esc stops playback."
                    }
                }
            }
        }

        // Collapsed Advanced & Legacy Options disclosure card
        GlassCard {
            Layout.fillWidth: true
            visible: page.section === 0
            tint: "#F4F7FF"
            implicitHeight: advancedCol.implicitHeight + 28

            ColumnLayout {
                id: advancedCol
                anchors.fill: parent
                anchors.margins: 14
                spacing: 12

                RowLayout {
                    Layout.fillWidth: true
                    spacing: 10
                    ColumnLayout {
                        Layout.fillWidth: true
                        Layout.minimumWidth: 0
                        spacing: 1
                        Label {
                            text: "Voice and screen settings"
                            color: Theme.text
                            font.pixelSize: 14
                            font.weight: Font.DemiBold
                        }
                        Label {
                            visible: !page.advancedOpen
                            Layout.fillWidth: true
                            elide: Text.ElideRight
                            color: Theme.muted
                            font.pixelSize: 11
                            text: "Hold-to-speak key, screen sharing and local practice"
                        }
                    }
                    GlassButton {
                        objectName: "toggleAdvancedCommands"
                        text: page.advancedOpen ? "Hide ▾" : "Show ▸"
                        implicitHeight: 32
                        implicitWidth: 82
                        onClicked: page.advancedOpen = !page.advancedOpen
                    }
                }

                ColumnLayout {
                    visible: page.advancedOpen
                    Layout.fillWidth: true
                    spacing: 14

                    Rectangle { Layout.fillWidth: true; implicitHeight: 1; color: Theme.outline }

                    // Legacy session & voice toggles
                    ColumnLayout {
                        Layout.fillWidth: true
                        spacing: 8
                        RowLayout {
                            Layout.fillWidth: true
                            spacing: 8
                            Rectangle {
                                implicitHeight: 26; implicitWidth: mode.implicitWidth + 20; radius: 13
                                color: page.armed ? "#D2F4EB" : "#FFFFFF"
                                border.width: 1
                                border.color: page.armed ? "#A8E0CF" : Theme.outline
                                Label {
                                    id: mode; anchors.centerIn: parent; font.bold: true; font.pixelSize: 11
                                    text: page.assistant ? "ASSISTANT" : !page.armed ? "OFF" : page.c.actions ? "ASK BEFORE RUNNING" : "PREVIEW ONLY"
                                    color: page.armed ? Theme.success : Theme.muted
                                }
                            }
                            Label { text: "Hold to speak"; color: Theme.text; font.pixelSize: 12; font.weight: Font.DemiBold }
                            GlassComboBox {
                                model: page.keys
                                Layout.preferredWidth: 84
                                enabled: page.s.commandsSupported === true && !page.c.busy
                                currentIndex: Math.max(0, page.keys.indexOf((page.c.key || "f8").toUpperCase()))
                                onActivated: page.configure(page.armed, !!page.c.actions, !!page.c.read, page.keys[currentIndex].toLowerCase())
                            }
                            Item { Layout.fillWidth: true }
                            GlassButton { text: "Stop"; danger: true; implicitHeight: 32; enabled: !!page.c.busy; onClicked: page.stopActive() }
                        }
                        Label {
                            Layout.fillWidth: true; wrapMode: Text.Wrap; color: Theme.muted; font.pixelSize: 12
                            text: !page.s.commandsSupported ? "Try the local practice field below. Global commands and highlights require Windows."
                                  : !page.s.clientEnabled ? "Start the client in System to use voice commands."
                                  : page.assistant ? "Right Ctrl / Left Ctrl dictation stays separate. " + (page.s.commandRoute || "")
                                  : "Hold the selected key, speak, then release. " + (page.s.commandRoute || "")
                        }
                        GlassCheck {
                            Layout.fillWidth: true
                            visible: !page.assistant; enabled: page.armed; checked: !!page.c.actions
                            text: "Allow browser shortcuts after I click Run once · Chrome, Edge and Firefox"
                            onClicked: page.configure(true, checked, !!page.c.read)
                        }
                        GlassCheck {
                            Layout.fillWidth: true
                            visible: !page.assistant; enabled: page.armed; checked: !!page.c.read
                            text: "Highlight one exact control using local accessibility labels · No clicks or screenshots"
                            onClicked: page.configure(true, !!page.c.actions, checked)
                        }
                        GlassCheck {
                            visible: page.assistant && page.geminiReady; Layout.fillWidth: true
                            objectName: "assistantLabels"; enabled: !page.c.busy
                            checked: !!(page.c.ai && page.c.ai.share)
                            text: "Let Decision 2 resolve unclear requests using filtered control and group labels (Google AI)."
                            onClicked: page.backend.configureDecision("", page.c.ai.cap, checked, false)
                        }
                    }

                    Rectangle { Layout.fillWidth: true; implicitHeight: 1; color: Theme.outline }

                    // Practice without a microphone
                    ColumnLayout {
                        Layout.fillWidth: true
                        spacing: 9
                        Label { text: "PRACTICE WITHOUT A MICROPHONE"; font.pixelSize: 11; font.bold: true; color: Theme.muted }
                        Flow {
                            Layout.fillWidth: true
                            spacing: 6
                            Repeater {
                                model: ["Minimize this window", "Move it to screen 2", "Click File in Notepad", "Click the YouTube tab"]
                                GlassButton { required property string modelData; text: modelData; implicitHeight: 32; onClicked: sample.text = modelData }
                            }
                        }
                        RowLayout {
                            Layout.fillWidth: true; spacing: 10
                            TextField {
                                id: sample; objectName: "practiceCommand"; Layout.fillWidth: true
                                placeholderText: "Try “Next tab then zoom in”"
                                maximumLength: 200; color: Theme.text; implicitHeight: 38
                                leftPadding: 12; selectByMouse: true
                                background: Rectangle { color: "white"; radius: 10; border.color: sample.activeFocus ? Theme.accent : Theme.outline }
                                onTextChanged: page.backend.practiceCommand(text)
                            }
                            Label { text: "→"; color: Theme.accent; font.pixelSize: 17 }
                            Label {
                                Layout.preferredWidth: Math.min(260, page.width * .35)
                                wrapMode: Text.Wrap; textFormat: Text.PlainText
                                text: sample.text ? (page.s.commandPreview || "") : "Local preview · No input sent"
                                color: Theme.accent; font.weight: Font.DemiBold; font.pixelSize: 12
                            }
                        }
                    }
                }
            }
        }

        ColumnLayout {
            Layout.fillWidth: true
            visible: page.section === 2
            spacing: 14

            AgentRoutingPanel {
                Layout.fillWidth: true
                backend: page.backend
            }

            GooglePanel {
                Layout.fillWidth: true
                backend: page.backend
            }
        }

        WorkflowEditor {
            Layout.fillWidth: true; Layout.minimumWidth: 0; Layout.maximumWidth: page.availableWidth - 12; visible: page.section === 1; backend: page.backend
            onPractice: phrase => { page.section = 0; page.advancedOpen = true; sample.text = ""; sample.text = phrase; sample.forceActiveFocus() }
        }

        TaskActivity {
            Layout.fillWidth: true
            Layout.minimumWidth: 0
            Layout.maximumWidth: page.availableWidth - 12
            visible: page.section === 3
            backend: page.backend
            info: page.c
        }

        Item { implicitHeight: 6 }
    }
}
