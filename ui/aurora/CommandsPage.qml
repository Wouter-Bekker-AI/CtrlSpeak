import QtQuick
import QtQuick.Controls
import QtQuick.Layouts
import "components"

ScrollView {
    id: page
    objectName: "commandsView"
    property int section: 0
    required property var backend
    readonly property var s: backend ? backend.state : ({})
    readonly property var c: s.commands || ({})
    readonly property bool assistant: !!c.assistant
    readonly property bool armed: c.enabled === true
    readonly property var keys: ["F8", "F9", "F10"]
    readonly property string selectedProvider: {
        var eff = c.effectiveTaskProvider || s.effectiveTaskProvider || ""
        if (eff === "openai" || eff === "gemini" || eff === "helium") return eff
        var raw = c.taskProvider || s.taskProvider || ""
        if (raw === "openai" || raw === "gemini" || raw === "helium") return raw
        if (openaiReady) return "openai"
        if (c.helium) return "helium"
        if (c.ai && c.ai.connected) return "gemini"
        return "openai"
    }
    readonly property string selectedModel: c.taskModel || s.taskModel || "gpt-6.1-terra"
    readonly property var taskModels: (c.taskModels && c.taskModels.length)
                                      ? c.taskModels
                                      : ((s.taskModels && s.taskModels.length)
                                         ? s.taskModels
                                         : ["gpt-6.1-terra", "gpt-6.2-sol", "gpt-6.3-astra"])
    readonly property bool openaiKeySaved: !!(s.openaiTasksReady || c.openaiTasksReady || s.openaiKeyPresent)
    readonly property bool openaiReady: !!(c.openaiTasksReady || s.openaiTasksReady)
    readonly property bool geminiReady: !!(c.ai && c.ai.connected)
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
    readonly property bool anyTaskEngineReady: openaiReady || heliumReady || geminiReady

    clip: true
    implicitWidth: 0
    contentWidth: availableWidth
    ScrollBar.horizontal.policy: ScrollBar.AlwaysOff

    function configure(enabled, actions, read, key) {
        backend.setCommands(enabled, actions, read, key || c.key || "f8")
    }
    function hotkeyIndex() {
        for (var i = 0; i < agentBarHotkeyChoices.length; ++i) {
            if (agentBarHotkeyChoices[i].id === agentBarHotkey) return i
        }
        return 0
    }
    function stopActive() {
        if (backend && typeof backend.stopAgent === "function") backend.stopAgent()
        else if (backend) backend.stopCommand()
    }

    ColumnLayout {
        width: page.availableWidth - 12
        spacing: 14

        RowLayout {
            Layout.fillWidth: true
            ColumnLayout {
                Layout.fillWidth: true; Layout.minimumWidth: 0; Layout.preferredWidth: 1
                spacing: 4
                Label { text: "Voice commands & agent"; font.pixelSize: 27; font.bold: true; color: Theme.text }
                Label {
                    Layout.fillWidth: true
                    text: page.assistant
                          ? (page.c.phase === "listening" ? "Listening · Esc pauses"
                             : page.c.busy ? (page.c.title + (page.c.message ? " · " + page.c.message : ""))
                             : "Agent Bar ready · Press " + (page.agentBarHotkey ? page.agentBarHotkeyLabel : (page.c.key || "f8").toUpperCase())
                               + ", click Listen in the bar, or hold " + (page.c.key || "f8").toUpperCase() + ".")
                          : !page.armed && page.s.decisionSaved
                          ? "Enabling Commands will also use your saved Decision 2 key. API charges may apply."
                          : "Right Ctrl still dictates. Choose how to control your screen."
                    color: Theme.muted; wrapMode: Text.Wrap; font.pixelSize: 13
                }
            }
            GlassButton {
                objectName: "toggleCommands"; visible: !page.assistant
                text: page.armed ? "Turn off" : "Enable this session"
                primary: false
                enabled: page.armed || (page.s.commandsSupported === true && page.s.clientEnabled === true)
                onClicked: page.configure(!page.armed, false, false)
            }
            GlassButton {
                objectName: "startAssistant"
                text: page.assistant ? "Stop assistant" : "Start assistant"
                enabled: page.assistant || (page.s.commandsSupported === true && !!page.s.clientEnabled && !page.c.busy)
                primary: !page.assistant; danger: page.assistant
                onClicked: page.backend.setAssistant(!page.assistant)
            }
        }

        RowLayout {
            Layout.fillWidth: true; spacing: 8
            Repeater {
                model: ["Controls", "Workflows", "Google AI", "Activity"]
                GlassButton {
                    required property string modelData; required property int index
                    text: modelData; primary: page.section === index
                    implicitHeight: 36
                    Layout.fillWidth: true; Layout.preferredWidth: 1
                    onClicked: page.section = index
                }
            }
        }

        GlassCard {
            visible: page.section === 0; Layout.fillWidth: true
            implicitHeight: assistantInfo.implicitHeight + 32
            tint: page.assistant ? "#DBF6F4" : "#E8EFFF"
            RowLayout {
                id: assistantInfo; anchors.fill: parent; anchors.margins: 16; spacing: 15
                AssistantOrb { pulsing: page.assistant; Layout.preferredWidth: 46; Layout.preferredHeight: 46 }
                ColumnLayout {
                    Layout.fillWidth: true; spacing: 6
                    RowLayout {
                        Layout.fillWidth: true; spacing: 8
                        Label {
                            text: page.assistant ? "Desktop assistant is on" : "Control apps across your screens"
                            color: Theme.text; font.bold: true; font.pixelSize: 17
                        }
                        Item { Layout.fillWidth: true }
                        Rectangle {
                            implicitHeight: 24; implicitWidth: enginePillLabel.implicitWidth + 18; radius: 12
                            color: page.anyTaskEngineReady ? "#D1F3E9" : "#EDF2FF"
                            Label {
                                id: enginePillLabel; anchors.centerIn: parent
                                font.pixelSize: 11; font.bold: true
                                color: page.anyTaskEngineReady ? Theme.success : Theme.muted
                                text: page.selectedProvider === "openai"
                                      ? (page.openaiReady ? "OPENAI · " + page.selectedModel : "OPENAI · KEY NEEDED")
                                      : page.selectedProvider === "helium"
                                      ? (page.heliumReady ? "HELIUM READY" : "HELIUM · SETUP")
                                      : (page.geminiReady ? "GEMINI READY" : "GEMINI · KEY NEEDED")
                            }
                        }
                    }
                    Label {
                        Layout.fillWidth: true; wrapMode: Text.Wrap; color: Theme.text
                        text: "Ask the floating Agent Bar to complete multi-step tasks across Display 1 and Display 2, or say “Show numbers” and “Click Edit under Shipping”. Esc interrupts immediately."
                    }
                    RowLayout {
                        visible: page.assistant; Layout.fillWidth: true
                        TextField {
                            objectName: "assistantText"; id: request; Layout.fillWidth: true; maximumLength: 600
                            placeholderText: page.c.tasks ? "Ask CtrlSpeak to do something, e.g. Open Chrome and search for hiking trails" : "Type a request, e.g. Maximize Notepad"
                            color: Theme.text; implicitHeight: 38; leftPadding: 12
                            background: Rectangle { color: "white"; radius: 10; border.color: request.activeFocus ? Theme.accent : Theme.outline }
                            onAccepted: if (execute.enabled) execute.clicked()
                        }
                        GlassButton {
                            id: execute; objectName: "runAssistantText"; text: "Run"
                            primary: true
                            enabled: page.assistant && !page.c.busy && request.text.trim().length > 0
                            onClicked: if (page.backend.runAssistantText(request.text)) request.clear()
                        }
                    }
                    GlassCheck {
                        visible: page.assistant; Layout.fillWidth: true
                        objectName: "desktopTasks"
                        checked: !!page.c.tasks
                        enabled: !!page.c.tasks || (!page.c.busy && !(page.s.heliumSaved && page.s.googleBusy) && page.anyTaskEngineReady)
                        text: "Autonomous tasks · " + (page.s.heliumSaved && page.s.googleBusy ? "Checking Helium sign-in…"
                              : page.selectedProvider === "openai" && page.openaiReady ? "OpenAI Vision (" + page.selectedModel + ") · full dual-monitor desktop control"
                              : page.selectedProvider === "helium" && page.heliumReady ? "Helium via your signed-in CLI"
                              : page.selectedProvider === "gemini" && page.geminiReady ? "Gemini API · multiple calls may incur charges"
                              : page.openaiReady ? "OpenAI Vision (" + page.selectedModel + ")"
                              : page.heliumReady ? "Helium via your signed-in CLI"
                              : page.geminiReady ? "Gemini API · multiple calls may incur charges"
                              : "Save an OpenAI key in System, or enable Gemini/Helium under Google AI")
                        onClicked: {
                            if (checked && !(page.c.taskProvider || page.s.taskProvider)
                                    && page.openaiReady && !page.heliumReady && !page.geminiReady
                                    && typeof page.backend.setTaskProvider === "function") {
                                page.backend.setTaskProvider("openai")
                            }
                            page.backend.setDesktopTasks(checked)
                        }
                    }
                    Label {
                        visible: page.assistant; Layout.fillWidth: true; wrapMode: Text.Wrap
                        color: Theme.muted; font.pixelSize: 12
                        text: "Can open apps, navigate Chrome, copy/paste across apps, and arrange windows across monitors. Password managers are redacted; payments, deletions and logins pause for review. Esc stops."
                    }
                    GlassCheck {
                        visible: page.assistant && page.geminiReady; Layout.fillWidth: true
                        objectName: "assistantLabels"; enabled: !page.c.busy
                        checked: !!(page.c.ai && page.c.ai.share)
                        text: "Let Decision 2 resolve unclear requests using filtered control and group labels. Uses your Google AI key and limit. Also enables Find."
                        onClicked: page.backend.configureDecision("", page.c.ai.cap, checked, false)
                    }
                    GlassCheck {
                        visible: page.assistant; Layout.fillWidth: true
                        objectName: "visionOptIn"
                        checked: !!page.c.vision
                        enabled: !!page.c.vision || (page.geminiReady && !page.c.busy)
                        text: "Gemini vision · Share the active window area including overlaps on local misses and every Gemini API task step. Uses your Google AI key and monthly limit."
                        onClicked: page.backend.shareAssistantScreen(checked)
                    }
                }
            }
        }

        GlassCard {
            Layout.fillWidth: true; visible: page.section === 0
            tint: "#F2F6FF"
            implicitHeight: engineCol.implicitHeight + 36
            ColumnLayout {
                id: engineCol; anchors.fill: parent; anchors.margins: 18; spacing: 11

                RowLayout {
                    Layout.fillWidth: true; spacing: 10
                    ColumnLayout {
                        Layout.fillWidth: true; spacing: 2
                        Label { text: "Autonomous vision engine"; color: Theme.text; font.pixelSize: 17; font.bold: true }
                        Label {
                            Layout.fillWidth: true; wrapMode: Text.Wrap; color: Theme.muted; font.pixelSize: 12
                            text: "OpenAI Vision Tasks is the primary dual-monitor engine. Gemini and Helium remain available alongside it."
                        }
                    }
                    Rectangle {
                        objectName: "openaiKeyStatusBadge"
                        implicitHeight: 28; implicitWidth: keyStatusLabel.implicitWidth + 22; radius: 14
                        color: page.openaiKeySaved ? "#D3F4EB" : "#FFF2DD"
                        border.width: 1
                        border.color: page.openaiKeySaved ? "#A6E2D1" : "#EBD1A7"
                        Label {
                            id: keyStatusLabel; anchors.centerIn: parent
                            font.pixelSize: 11; font.bold: true
                            color: page.openaiKeySaved ? Theme.success : Theme.warning
                            text: page.openaiKeySaved
                                  ? "●  OpenAI key saved in Credential Manager"
                                  : "○  No OpenAI key saved"
                        }
                    }
                }

                RowLayout {
                    Layout.fillWidth: true; spacing: 8
                    GlassButton {
                        objectName: "providerOpenai"
                        Layout.fillWidth: true; Layout.preferredWidth: 1; implicitHeight: 38
                        primary: page.selectedProvider === "openai"
                        enabled: page.s.commandsSupported === true && !page.c.busy
                        text: (page.selectedProvider === "openai" ? "●  " : "") + (page.openaiKeySaved ? "OpenAI Vision · Ready" : "OpenAI Vision · Primary")
                        onClicked: if (typeof page.backend.setTaskProvider === "function") page.backend.setTaskProvider("openai")
                    }
                    GlassButton {
                        objectName: "providerGemini"
                        Layout.fillWidth: true; Layout.preferredWidth: 1; implicitHeight: 38
                        primary: page.selectedProvider === "gemini"
                        enabled: page.s.commandsSupported === true && !page.c.busy
                        text: (page.selectedProvider === "gemini" ? "●  " : "") + (page.geminiReady ? "Gemini · Ready" : "Gemini")
                        onClicked: if (typeof page.backend.setTaskProvider === "function") page.backend.setTaskProvider("gemini")
                    }
                    GlassButton {
                        objectName: "providerHelium"
                        Layout.fillWidth: true; Layout.preferredWidth: 1; implicitHeight: 38
                        primary: page.selectedProvider === "helium"
                        enabled: page.s.commandsSupported === true && !page.c.busy
                        text: (page.selectedProvider === "helium" ? "●  " : "") + (page.heliumReady ? "Helium · Ready" : "Helium")
                        onClicked: if (typeof page.backend.setTaskProvider === "function") page.backend.setTaskProvider("helium")
                    }
                }

                Flow {
                    Layout.fillWidth: true
                    spacing: 12
                    RowLayout {
                        spacing: 8
                        Label { text: "OpenAI model"; color: Theme.text; font.weight: Font.DemiBold }
                        GlassComboBox {
                            id: modelSelector
                            objectName: "taskModelSelector"
                            Layout.preferredWidth: 168
                            model: page.taskModels
                            enabled: page.s.commandsSupported === true && !page.c.busy && page.selectedProvider === "openai"
                            currentIndex: Math.max(0, page.taskModels.indexOf(page.selectedModel))
                            onActivated: if (typeof page.backend.setTaskModel === "function") page.backend.setTaskModel(page.taskModels[currentIndex])
                        }
                    }
                    RowLayout {
                        spacing: 8
                        Label { text: "Agent Bar hotkey"; color: Theme.text; font.weight: Font.DemiBold }
                        GlassComboBox {
                            id: hotkeySelector
                            objectName: "agentBarHotkeySelector"
                            Layout.preferredWidth: 152
                            model: page.agentBarHotkeyChoices
                            textRole: "label"
                            enabled: page.s.commandsSupported === true && !page.c.busy
                            currentIndex: page.hotkeyIndex()
                            onActivated: if (typeof page.backend.setAgentBarHotkey === "function") page.backend.setAgentBarHotkey(page.agentBarHotkeyChoices[currentIndex].id)
                        }
                    }
                    GlassButton {
                        objectName: "openSystemForOpenai"
                        visible: !page.openaiKeySaved
                        implicitHeight: 38
                        text: "Save OpenAI key in System →"
                        onClicked: page.backend.action("openSystem")
                    }
                }

                GlassCheck {
                    objectName: "assistantAutoEnableCheck"
                    Layout.fillWidth: true
                    checked: !!page.s.assistantAutoEnable
                    enabled: page.s.commandsSupported === true && !page.c.busy
                    text: "Start floating Agent Bar automatically on launch (Right Ctrl / Left Ctrl dictation stays separate)"
                    onClicked: if (typeof page.backend.setAssistantAutoEnable === "function") page.backend.setAssistantAutoEnable(checked)
                }

                Label {
                    Layout.fillWidth: true; wrapMode: Text.Wrap; color: Theme.muted; font.pixelSize: 12
                    text: "OpenAI Vision uses your saved Windows Credential Manager key with store: false and never logs secrets. Manage Gemini or Helium under Google AI."
                }
            }
        }

        GooglePanel {
            Layout.fillWidth: true; visible: page.section === 2; backend: page.backend
        }

        WorkflowEditor {
            Layout.fillWidth: true; Layout.minimumWidth: 0; Layout.maximumWidth: page.availableWidth - 12; visible: page.section === 1; backend: page.backend
            onPractice: phrase => { page.section = 0; sample.text = ""; sample.text = phrase; sample.forceActiveFocus() }
        }

        GlassCard {
            Layout.fillWidth: true; visible: page.section === 0
            tint: "#E7EFFF"
            implicitHeight: controlCol.implicitHeight + 36
            ColumnLayout {
                id: controlCol; anchors.fill: parent; anchors.margins: 18; spacing: 9
                RowLayout {
                    Layout.fillWidth: true
                    Rectangle {
                        implicitHeight: 27; implicitWidth: mode.implicitWidth + 24; radius: 13
                        color: page.armed ? "#D2F4EB" : "#F8FAFF"
                        Label {
                            id: mode; anchors.centerIn: parent; font.bold: true; font.pixelSize: 11
                            text: page.assistant ? "ASSISTANT" : !page.armed ? "OFF" : page.c.actions ? "ASK BEFORE RUNNING" : "PREVIEW ONLY"
                            color: page.armed ? Theme.success : Theme.muted
                        }
                    }
                    Label { text: "Hold to speak"; color: Theme.text; font.weight: Font.DemiBold; Layout.leftMargin: 8 }
                    GlassComboBox {
                        model: page.keys
                        Layout.preferredWidth: 88
                        enabled: page.s.commandsSupported === true && !page.c.busy
                        currentIndex: Math.max(0, page.keys.indexOf((page.c.key || "f8").toUpperCase()))
                        onActivated: page.configure(page.armed, !!page.c.actions, !!page.c.read, page.keys[currentIndex].toLowerCase())
                    }
                    Item { Layout.fillWidth: true }
                    Label { text: "Esc cancels"; color: Theme.muted; font.pixelSize: 12 }
                    GlassButton { text: "Stop"; danger: true; enabled: !!page.c.busy; onClicked: page.stopActive() }
                }
                Label {
                    Layout.fillWidth: true; wrapMode: Text.Wrap; color: Theme.muted
                    text: !page.s.commandsSupported ? "Try the local practice field below. Global commands and highlights require Windows."
                          : !page.s.clientEnabled ? "Start the client in System to use voice commands."
                          : page.assistant ? "Tap to listen until Esc or 90 seconds of silence. Each spoken phrase goes to your speech backend. " + (page.s.commandRoute || "")
                          : "Hold the selected key, speak, then release. Enable this session starts in preview mode. " + (page.s.commandRoute || "")
                }
                Rectangle { visible: !page.assistant; Layout.fillWidth: true; implicitHeight: 1; color: Theme.outline }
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
                Label { Layout.fillWidth: true; wrapMode: Text.Wrap; visible: text.length > 0; color: Theme.error; text: page.s.commandError || "" }
            }
        }

        GlassCard {
            Layout.fillWidth: true
            visible: page.section === 0
            implicitHeight: practice.implicitHeight + 38
            ColumnLayout {
                id: practice; anchors.fill: parent; anchors.margins: 19; spacing: 11
                Label { text: "Practice without a microphone"; color: Theme.text; font.pixelSize: 17; font.bold: true }
                Flow {
                    Layout.fillWidth: true
                    spacing: 6
                    Repeater {
                        model: ["Minimize this window", "Move it to screen 2", "Click File in Notepad", "Click the YouTube tab"]
                        GlassButton { required property string modelData; text: modelData; implicitHeight: 36; onClicked: sample.text = modelData }
                    }
                }
                RowLayout {
                    Layout.fillWidth: true; spacing: 12
                    TextField {
                        id: sample; objectName: "practiceCommand"; Layout.fillWidth: true
                        placeholderText: "Try “Next tab then zoom in”"
                        maximumLength: 200; color: Theme.text; implicitHeight: 42
                        leftPadding: 12; selectByMouse: true
                        background: Rectangle { color: "white"; radius: 10; border.color: sample.activeFocus ? Theme.accent : Theme.outline }
                        onTextChanged: page.backend.practiceCommand(text)
                    }
                    Label { text: "→"; color: Theme.accent; font.pixelSize: 19 }
                    Label {
                        Layout.preferredWidth: Math.min(300, page.width * .38)
                        wrapMode: Text.Wrap; textFormat: Text.PlainText
                        text: sample.text ? (page.s.commandPreview || "") : "Local preview · No input sent"
                        color: Theme.accent; font.weight: Font.DemiBold
                    }
                }
            }
        }

        GlassCard {
            Layout.fillWidth: true
            visible: page.section === 3
            implicitHeight: activity.implicitHeight + 36
            ColumnLayout {
                id: activity; anchors.fill: parent; anchors.margins: 18; spacing: 10
                Label { text: "Agent activity"; color: Theme.text; font.pixelSize: 17; font.bold: true }
                Label {
                    Layout.fillWidth: true; wrapMode: Text.Wrap; color: Theme.muted
                    text: page.c.busy ? page.c.title + "  ·  " + page.c.message : "Last eight voice requests in memory. Turn off to clear. No automatic retries."
                    textFormat: Text.PlainText
                }
                Repeater {
                    model: page.c.history || []
                    RowLayout {
                        required property var modelData
                        Layout.fillWidth: true
                        Label { text: modelData.action; font.bold: true; color: Theme.text; Layout.preferredWidth: 108 }
                        Label { text: [modelData.app, modelData.route].filter(v => !!v).join(" · "); color: Theme.muted; Layout.preferredWidth: 142; wrapMode: Text.Wrap }
                        Label { text: modelData.result; textFormat: Text.PlainText; color: Theme.text; Layout.fillWidth: true; wrapMode: Text.Wrap }
                        Label { text: modelData.elapsed + " ms"; color: Theme.muted }
                    }
                }
            }
        }

        Item { implicitHeight: 6 }
    }
}
