import QtQuick
import QtQuick.Controls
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
    readonly property string readyBadgeText: {
        if (selectedProvider === "openai" && openaiReady) return "●  Ready · " + selectedModel
        if (selectedProvider === "helium" && heliumReady) return "●  Ready · Helium"
        if (selectedProvider === "gemini" && geminiReady) return "●  Ready · Gemini"
        if (openaiReady) return "●  Ready · " + selectedModel
        if (heliumReady) return "●  Ready · Helium"
        if (geminiReady) return "●  Ready · Gemini"
        return "○  Add OpenAI key in System"
    }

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
        width: page.availableWidth - 12
        spacing: 14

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
                             : page.c.busy ? (page.c.title + (page.c.message ? " · " + page.c.message : ""))
                             : (page.agentBarHotkey
                                ? "Press " + page.agentBarHotkeyLabel + " anywhere to ask, or type below. Esc stops."
                                : "Ask from the floating bar or type below. Esc stops."))
                          : "Press one hotkey or click Open Agent Bar to control apps across your screens."
                    color: Theme.muted; wrapMode: Text.Wrap; font.pixelSize: 13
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
                primary: false
                danger: page.assistant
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

        // Single clean Skydive-grade Hero Card
        GlassCard {
            visible: page.section === 0
            Layout.fillWidth: true
            implicitHeight: heroCol.implicitHeight + 36
            tint: page.assistant ? "#DFF7F4" : "#EAF1FF"

            ColumnLayout {
                id: heroCol
                anchors.fill: parent
                anchors.margins: 18
                spacing: 14

                RowLayout {
                    Layout.fillWidth: true
                    spacing: 14

                    AssistantOrb {
                        pulsing: page.assistant
                        Layout.preferredWidth: 44
                        Layout.preferredHeight: 44
                    }

                    ColumnLayout {
                        Layout.fillWidth: true
                        Layout.minimumWidth: 0
                        spacing: 5

                        Label {
                            text: page.assistant ? "Ready to help" : "Ask CtrlSpeak to act on your screen"
                            color: Theme.text
                            font.bold: true
                            font.pixelSize: 18
                            elide: Text.ElideRight
                            Layout.fillWidth: true
                        }

                        RowLayout {
                            Layout.fillWidth: true
                            spacing: 8
                            Rectangle {
                                objectName: "openaiKeyStatusBadge"
                                implicitHeight: 24
                                implicitWidth: statusBadgeText.implicitWidth + 18
                                radius: 12
                                color: page.anyTaskEngineReady ? "#D1F3E9" : "#FFF2DD"
                                border.width: 1
                                border.color: page.anyTaskEngineReady ? "#A5E0CF" : "#EAD0A2"
                                Label {
                                    id: statusBadgeText
                                    anchors.centerIn: parent
                                    font.pixelSize: 11
                                    font.bold: true
                                    color: page.anyTaskEngineReady ? Theme.success : Theme.warning
                                    text: page.readyBadgeText
                                }
                            }
                            GlassButton {
                                objectName: "openSystemForOpenai"
                                visible: !page.anyTaskEngineReady
                                text: "Add key →"
                                implicitHeight: 26
                                leftPadding: 10
                                rightPadding: 10
                                onClicked: page.backend.action("openSystem")
                            }
                        }
                    }

                    GlassButton {
                        objectName: "openAgentBarButton"
                        primary: true
                        implicitHeight: 42
                        Layout.minimumWidth: implicitWidth
                        enabled: page.s.commandsSupported === true && page.s.clientEnabled === true && !page.c.busy
                        text: page.agentBarHotkey
                              ? "Open Agent Bar (" + page.agentBarHotkeyLabel.replace(/\s*\+\s*/g, "+") + ")"
                              : "Open Agent Bar"
                        onClicked: page.openAgentBar()
                    }
                }

                RowLayout {
                    Layout.fillWidth: true
                    spacing: 8

                    TextField {
                        objectName: "assistantText"
                        id: request
                        Layout.fillWidth: true
                        maximumLength: 600
                        placeholderText: "Ask CtrlSpeak to do something…"
                        color: Theme.text
                        implicitHeight: 42
                        leftPadding: 13
                        selectByMouse: true
                        background: Rectangle {
                            color: "white"
                            radius: 11
                            border.width: 1
                            border.color: request.activeFocus ? Theme.accent : Theme.outline
                        }
                        onAccepted: if (execute.enabled) execute.clicked()
                    }

                    GlassButton {
                        id: execute
                        objectName: "runAssistantText"
                        text: "Run"
                        primary: true
                        implicitHeight: 42
                        implicitWidth: 84
                        enabled: !page.c.busy && request.text.trim().length > 0 && (
                            page.assistant || (page.s.commandsSupported === true && page.s.clientEnabled === true)
                        )
                        onClicked: page.submitPrompt()
                    }

                    GlassButton {
                        visible: !!page.c.busy
                        text: "Stop"
                        danger: true
                        implicitHeight: 42
                        onClicked: page.stopActive()
                    }
                }

                Rectangle {
                    Layout.fillWidth: true
                    implicitHeight: 1
                    color: "#D3E0F6"
                }

                Flow {
                    Layout.fillWidth: true
                    spacing: 12

                    RowLayout {
                        spacing: 7
                        Label { text: "Model"; color: Theme.muted; font.pixelSize: 12; font.weight: Font.DemiBold }
                        GlassComboBox {
                            id: modelSelector
                            objectName: "taskModelSelector"
                            Layout.preferredWidth: 158
                            model: page.taskModels
                            enabled: page.s.commandsSupported === true && !page.c.busy && page.selectedProvider === "openai"
                            currentIndex: Math.max(0, page.taskModels.indexOf(page.selectedModel))
                            onActivated: if (typeof page.backend.setTaskModel === "function") page.backend.setTaskModel(page.taskModels[currentIndex])
                        }
                    }

                    RowLayout {
                        spacing: 7
                        Label { text: "Hotkey"; color: Theme.muted; font.pixelSize: 12; font.weight: Font.DemiBold }
                        GlassComboBox {
                            id: hotkeySelector
                            objectName: "agentBarHotkeySelector"
                            Layout.preferredWidth: 146
                            model: page.agentBarHotkeyChoices
                            textRole: "label"
                            enabled: page.s.commandsSupported === true && !page.c.busy
                            currentIndex: page.hotkeyIndex()
                            onActivated: if (typeof page.backend.setAgentBarHotkey === "function") page.backend.setAgentBarHotkey(page.agentBarHotkeyChoices[currentIndex].id)
                        }
                    }

                    GlassCheck {
                        objectName: "assistantAutoEnableCheck"
                        height: 36
                        checked: !!page.s.assistantAutoEnable
                        enabled: page.s.commandsSupported === true && !page.c.busy
                        text: "Ready on startup"
                        onClicked: if (typeof page.backend.setAssistantAutoEnable === "function") page.backend.setAssistantAutoEnable(checked)
                    }

                    GlassCheck {
                        objectName: "desktopTasks"
                        visible: page.assistant
                        height: 36
                        checked: !!page.c.tasks
                        enabled: !!page.c.tasks || (!page.c.busy && !(page.s.heliumSaved && page.s.googleBusy) && page.anyTaskEngineReady)
                        text: "Autonomous tasks"
                        onClicked: {
                            if (checked && !(page.c.taskProvider || page.s.taskProvider)
                                    && page.openaiReady && !page.heliumReady && !page.geminiReady
                                    && typeof page.backend.setTaskProvider === "function") {
                                page.backend.setTaskProvider("openai")
                            }
                            page.backend.setDesktopTasks(checked)
                        }
                    }
                }

                Label {
                    Layout.fillWidth: true
                    wrapMode: Text.Wrap
                    visible: (page.s.commandError || "").length > 0
                    color: Theme.error
                    font.pixelSize: 12
                    text: page.s.commandError || ""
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
                            text: "Advanced & legacy options"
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
                            text: "Engine switcher · Hold-to-speak key · Legacy browser & Gemini toggles · Text practice"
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

                    // Engine switcher
                    ColumnLayout {
                        Layout.fillWidth: true
                        spacing: 8
                        Label { text: "VISION ENGINE"; font.pixelSize: 11; font.bold: true; color: Theme.muted }
                        RowLayout {
                            Layout.fillWidth: true
                            spacing: 8
                            GlassButton {
                                objectName: "providerOpenai"
                                Layout.fillWidth: true; Layout.preferredWidth: 1; implicitHeight: 36
                                primary: page.selectedProvider === "openai"
                                enabled: page.s.commandsSupported === true && !page.c.busy
                                text: (page.selectedProvider === "openai" ? "●  " : "") + (page.openaiKeySaved ? "OpenAI Vision · Ready" : "OpenAI Vision")
                                onClicked: if (typeof page.backend.setTaskProvider === "function") page.backend.setTaskProvider("openai")
                            }
                            GlassButton {
                                objectName: "providerGemini"
                                Layout.fillWidth: true; Layout.preferredWidth: 1; implicitHeight: 36
                                primary: page.selectedProvider === "gemini"
                                enabled: page.s.commandsSupported === true && !page.c.busy
                                text: (page.selectedProvider === "gemini" ? "●  " : "") + (page.geminiReady ? "Gemini · Ready" : "Gemini")
                                onClicked: if (typeof page.backend.setTaskProvider === "function") page.backend.setTaskProvider("gemini")
                            }
                            GlassButton {
                                objectName: "providerHelium"
                                Layout.fillWidth: true; Layout.preferredWidth: 1; implicitHeight: 36
                                primary: page.selectedProvider === "helium"
                                enabled: page.s.commandsSupported === true && !page.c.busy
                                text: (page.selectedProvider === "helium" ? "●  " : "") + (page.heliumReady ? "Helium · Ready" : "Helium")
                                onClicked: if (typeof page.backend.setTaskProvider === "function") page.backend.setTaskProvider("helium")
                            }
                        }
                        Label {
                            Layout.fillWidth: true; wrapMode: Text.Wrap; color: Theme.muted; font.pixelSize: 11
                            text: "OpenAI Vision uses your saved Windows Credential Manager key (store: false). Manage Gemini or Helium under Google AI."
                        }
                    }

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
                        GlassCheck {
                            visible: page.assistant; Layout.fillWidth: true
                            objectName: "visionOptIn"
                            checked: !!page.c.vision
                            enabled: !!page.c.vision || (page.geminiReady && !page.c.busy)
                            text: "Gemini vision · Share the active window area on local misses and Gemini API task steps."
                            onClicked: page.backend.shareAssistantScreen(checked)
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

        GooglePanel {
            Layout.fillWidth: true; visible: page.section === 2; backend: page.backend
        }

        WorkflowEditor {
            Layout.fillWidth: true; Layout.minimumWidth: 0; Layout.maximumWidth: page.availableWidth - 12; visible: page.section === 1; backend: page.backend
            onPractice: phrase => { page.section = 0; page.advancedOpen = true; sample.text = ""; sample.text = phrase; sample.forceActiveFocus() }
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
