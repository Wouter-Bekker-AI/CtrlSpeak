import QtQuick
import QtQuick.Controls
import QtQuick.Layouts
import "components"

ScrollView {
    id: page
    objectName: "keyPhrasesView"
    required property var backend

    readonly property var s: backend ? backend.state : ({})
    readonly property bool supported: s.keyPhrasesSupported === true
    readonly property bool masterEnabled: s.keyPhrasesEnabled === true
    readonly property bool playbackSupported: s.keyPhrasesPlaybackSupported === true
    readonly property bool pausePlayback: s.keyPhrasesPausePlayback === true
    readonly property bool audioPaused: runtimeState === "paused_playback" || runtimeState === "paused_meter"
    readonly property bool inDictation: s.keyPhrasesInDictation !== undefined ? !!s.keyPhrasesInDictation : true
    readonly property string routeId: s.keyPhrasesRoute || "ubuntu-gpu-openai"
    readonly property string feedbackId: s.keyPhrasesFeedback || "tick"
    readonly property string matchModeId: s.keyPhrasesMatchMode || "balanced"
    readonly property string sensitivityId: s.keyPhrasesSensitivity || "balanced"
    readonly property string runtimeState: s.keyPhrasesRuntimeState || (masterEnabled ? "armed" : "off")
    readonly property string runtimeLabel: s.keyPhrasesRuntimeLabel || (masterEnabled ? "Armed" : "Off")
    readonly property bool routeReady: s.keyPhrasesRouteReady !== undefined ? !!s.keyPhrasesRouteReady : true
    readonly property string routeNotice: s.keyPhrasesRouteNotice || ""
    readonly property string statusText: s.keyPhrasesStatus || ""
    readonly property string errorText: s.keyPhrasesError || ""
    readonly property int discardedCount: Number(s.keyPhrasesDiscardedCount || 0)
    readonly property var recentEvents: s.keyPhrasesRecentEvents || []

    readonly property var routeChoices: (s.keyPhrasesRouteChoices && s.keyPhrasesRouteChoices.length)
        ? s.keyPhrasesRouteChoices
        : [
            {id: "ubuntu-gpu-openai", label: "Ubuntu GPU → OpenAI", detail: "Gateway Ubuntu GPU first, OpenAI fallback; ignores Tiny."},
            {id: "ubuntu-gpu-only", label: "Ubuntu GPU only", detail: "Private LAN Ubuntu GPU only; zero cloud fallback."},
            {id: "private-lan-free", label: "Private LAN Free (GPU → Tiny)", detail: "Free private LAN GPU then gateway tiny; zero OpenAI usage."},
            {id: "local-whisper", label: "Local Embedded Whisper", detail: "Fully offline embedded Whisper on this computer."}
        ]
    readonly property var feedbackChoices: (s.keyPhrasesFeedbackChoices && s.keyPhrasesFeedbackChoices.length)
        ? s.keyPhrasesFeedbackChoices
        : [
            {id: "tick", label: "Subtle audio tick", detail: "Soft confirmation tick only; zero visual interruption."},
            {id: "tick_toast", label: "Tick + brief toast", detail: "Soft tick plus a brief non-activating confirmation toast."},
            {id: "silent", label: "Silent", detail: "Trigger silently without audio or visual confirmation."}
        ]
    readonly property var matchModeChoices: (s.keyPhrasesMatchModeChoices && s.keyPhrasesMatchModeChoices.length)
        ? s.keyPhrasesMatchModeChoices
        : [
            {id: "balanced", label: "Balanced", detail: "Exact, compound, aliases, and multi-word phonetic; single-word strict."},
            {id: "strict", label: "Strict", detail: "Exact normalized phrase and explicit aliases only."}
        ]
    readonly property var sensitivityChoices: (s.keyPhrasesSensitivityChoices && s.keyPhrasesSensitivityChoices.length)
        ? s.keyPhrasesSensitivityChoices
        : [
            {id: "snappy", label: "Snappy", detail: "Faster endpointing for quiet rooms."},
            {id: "balanced", label: "Balanced", detail: "Recommended monologue guard and endpointing."},
            {id: "strict_noisy", label: "Strict noisy room", detail: "Longer pre-silence and higher noise floor for busy rooms."}
        ]
    readonly property var actionChoices: (s.keyPhraseActionChoices && s.keyPhraseActionChoices.length)
        ? s.keyPhraseActionChoices
        : [
            {id: "action:agent_bar", label: "Open Agent Bar"},
            {id: "action:agent_listen", label: "Start Agent Listening"},
            {id: "action:stop_agent", label: "Stop Agent Task"},
            {id: "action:toggle_hands_free", label: "Toggle Hands-Free Dictation"},
            {id: "action:scroll_up", label: "Scroll up"},
            {id: "action:scroll_down", label: "Scroll down"}
        ]
    readonly property var phrases: (s.keyPhrases && s.keyPhrases.length)
        ? s.keyPhrases
        : (s.offlinePresentation ? [
            {id: "preset_hey_assistant", phrase: "Hey assistant", target: "action:agent_listen", targetType: "action", targetLabel: "Start Agent Listening", aliases: [], aliasesText: "", enabled: true, singleWordFuzzy: false},
            {id: "preset_hey_skydive", phrase: "Hey Skydive", target: "ctrl+shift+space", targetType: "hotkey", targetLabel: "Ctrl + Shift + Space", aliases: [], aliasesText: "", enabled: true, singleWordFuzzy: false},
            {id: "preset_escape", phrase: "Escape", target: "escape", targetType: "hotkey", targetLabel: "Esc", aliases: [], aliasesText: "", enabled: true, singleWordFuzzy: false},
            {id: "preset_copy_this", phrase: "Copy this", target: "ctrl+c", targetType: "hotkey", targetLabel: "Ctrl + C", aliases: [], aliasesText: "", enabled: true, singleWordFuzzy: false},
            {id: "preset_paste_this", phrase: "Paste this", target: "ctrl+v", targetType: "hotkey", targetLabel: "Ctrl + V", aliases: [], aliasesText: "", enabled: true, singleWordFuzzy: false},
            {id: "preset_select_all", phrase: "Select all", target: "ctrl+a", targetType: "hotkey", targetLabel: "Ctrl + A", aliases: [], aliasesText: "", enabled: true, singleWordFuzzy: false},
            {id: "preset_cut_this", phrase: "Cut this", target: "ctrl+x", targetType: "hotkey", targetLabel: "Ctrl + X", aliases: [], aliasesText: "", enabled: true, singleWordFuzzy: false},
            {id: "preset_scroll_up", phrase: "Scroll up", target: "action:scroll_up", targetType: "action", targetLabel: "Scroll up", aliases: [], aliasesText: "", enabled: true, singleWordFuzzy: false},
            {id: "preset_scroll_down", phrase: "Scroll down", target: "action:scroll_down", targetType: "action", targetLabel: "Scroll down", aliases: [], aliasesText: "", enabled: true, singleWordFuzzy: false}
        ] : [])
    readonly property int enabledCount: {
        var count = 0
        for (var i = 0; i < phrases.length; ++i) {
            if (phrases[i].enabled !== false) count++
        }
        return count
    }

    property bool editorOpen: false
    property string editId: ""
    property string editPhrase: ""
    property string editAliases: ""
    property string editTargetType: "hotkey"
    property string editTarget: ""
    property bool editEnabled: true
    property bool editSingleWordFuzzy: false
    property bool recordingShortcut: false
    property var targetValidation: ({valid: true, canonical: "", label: "", warning: "", error: ""})
    property var dryRunResult: null
    property bool activityOpen: false

    clip: true
    implicitWidth: 0
    contentWidth: availableWidth
    ScrollBar.horizontal.policy: ScrollBar.AlwaysOff

    function indexForId(list, value) {
        for (var i = 0; i < list.length; ++i) {
            if (list[i].id === value) return i
        }
        return 0
    }

    function detailForId(list, value) {
        for (var i = 0; i < list.length; ++i) {
            if (list[i].id === value) return list[i].detail || ""
        }
        return ""
    }

    function isSingleWord(text) {
        var trimmed = String(text || "").trim()
        return trimmed.length > 0 && trimmed.split(/\s+/).length === 1
    }

    function validateTarget(target) {
        var raw = String(target || "").trim()
        if (!raw.length) {
            targetValidation = {valid: false, canonical: "", label: "", warning: "", error: "Enter a hotkey combo, select a CtrlSpeak action, or write an Assistant prompt."}
            return
        }
        if (backend && typeof backend.validateKeyPhraseTarget === "function") {
            targetValidation = backend.validateKeyPhraseTarget(raw)
        } else if (raw.toLowerCase().indexOf("prompt:") === 0) {
            var body = raw.slice(7).trim()
            if (!body.length || body.length > 300) {
                targetValidation = {valid: false, canonical: "", label: "", warning: "", error: "Enter a prompt between 1 and 300 characters."}
            } else {
                targetValidation = {valid: true, canonical: "prompt:" + body, label: "Ask: " + body, warning: "", error: ""}
            }
        } else {
            targetValidation = {valid: true, canonical: raw.toLowerCase(), label: raw, warning: "", error: ""}
        }
    }

    function startAdd() {
        editId = ""
        editPhrase = ""
        editAliases = ""
        editTargetType = "hotkey"
        editTarget = ""
        editEnabled = true
        editSingleWordFuzzy = false
        recordingShortcut = false
        targetValidation = {valid: true, canonical: "", label: "", warning: "", error: ""}
        editorOpen = true
        phraseInputField.forceActiveFocus()
    }

    function startEdit(entry) {
        editId = String(entry.id || "")
        editPhrase = String(entry.phrase || "")
        editAliases = String(entry.aliasesText !== undefined ? entry.aliasesText : ((entry.aliases || []).join(", ")))
        editTarget = String(entry.target || "")
        if (entry.targetType === "prompt" || editTarget.toLowerCase().indexOf("prompt:") === 0) {
            editTargetType = "prompt"
        } else if (entry.targetType === "action" || editTarget.indexOf("action:") === 0) {
            editTargetType = "action"
        } else {
            editTargetType = "hotkey"
        }
        editEnabled = entry.enabled !== false
        editSingleWordFuzzy = !!entry.singleWordFuzzy
        recordingShortcut = false
        validateTarget(editTarget)
        editorOpen = true
        phraseInputField.forceActiveFocus()
    }

    function commitEdit() {
        var trimmedPhrase = editPhrase.trim()
        var trimmedTarget = editTarget.trim()
        if (trimmedTarget.toLowerCase().indexOf("prompt:") === 0) {
            var promptBody = trimmedTarget.slice(7).trim()
            trimmedTarget = promptBody.length > 0 ? ("prompt:" + promptBody) : ""
        }
        if (!trimmedPhrase.length || !trimmedTarget.length) return
        validateTarget(trimmedTarget)
        if (!targetValidation.valid) return
        if (backend && typeof backend.saveKeyPhrase === "function") {
            var ok = backend.saveKeyPhrase({
                id: editId,
                phrase: trimmedPhrase,
                target: targetValidation.canonical || trimmedTarget,
                aliases: editAliases,
                enabled: editEnabled,
                singleWordFuzzy: editSingleWordFuzzy
            })
            if (ok) {
                editorOpen = false
                recordingShortcut = false
            }
        }
    }

    function runDryRun(sampleText) {
        var text = String(sampleText || "").trim()
        if (!text.length) {
            dryRunResult = null
            return
        }
        if (backend && typeof backend.dryRunKeyPhrase === "function") {
            dryRunResult = backend.dryRunKeyPhrase(text)
        }
    }

    function keyEventToCombo(event) {
        var modKeys = [Qt.Key_Control, Qt.Key_Shift, Qt.Key_Alt, Qt.Key_Meta, Qt.Key_AltGr]
        if (modKeys.indexOf(event.key) >= 0) return ""
        var parts = []
        if (event.modifiers & Qt.ControlModifier) parts.push("ctrl")
        if (event.modifiers & Qt.AltModifier) parts.push("alt")
        if (event.modifiers & Qt.ShiftModifier) parts.push("shift")
        if (event.modifiers & Qt.MetaModifier) parts.push("win")

        var keyMap = {}
        keyMap[Qt.Key_Space] = "space"
        keyMap[Qt.Key_Return] = "enter"
        keyMap[Qt.Key_Enter] = "enter"
        keyMap[Qt.Key_Tab] = "tab"
        keyMap[Qt.Key_Backtab] = "tab"
        keyMap[Qt.Key_Escape] = "escape"
        keyMap[Qt.Key_Backspace] = "backspace"
        keyMap[Qt.Key_Delete] = "delete"
        keyMap[Qt.Key_Up] = "up"
        keyMap[Qt.Key_Down] = "down"
        keyMap[Qt.Key_Left] = "left"
        keyMap[Qt.Key_Right] = "right"
        keyMap[Qt.Key_PageUp] = "pageup"
        keyMap[Qt.Key_PageDown] = "pagedown"
        keyMap[Qt.Key_Home] = "home"
        keyMap[Qt.Key_End] = "end"
        keyMap[Qt.Key_Insert] = "insert"
        for (var fn = 1; fn <= 12; ++fn) {
            keyMap[Qt.Key_F1 + fn - 1] = "f" + fn
        }

        var keyName = keyMap[event.key] || ""
        if (!keyName) {
            if (event.key >= Qt.Key_A && event.key <= Qt.Key_Z) {
                keyName = String.fromCharCode(97 + (event.key - Qt.Key_A))
            } else if (event.key >= Qt.Key_0 && event.key <= Qt.Key_9) {
                keyName = String.fromCharCode(48 + (event.key - Qt.Key_0))
            }
        }
        if (!keyName) return ""
        parts.push(keyName)
        return parts.join("+")
    }

    ColumnLayout {
        width: page.availableWidth - 12
        spacing: 14

        RowLayout {
            Layout.fillWidth: true
            spacing: 12

            ColumnLayout {
                Layout.fillWidth: true
                Layout.minimumWidth: 0
                spacing: 4

                Label {
                    text: "Key phrases"
                    font.pixelSize: 27
                    font.bold: true
                    color: Theme.text
                }
                Label {
                    Layout.fillWidth: true
                    wrapMode: Text.Wrap
                    font.pixelSize: 13
                    color: Theme.muted
                    text: page.audioPaused
                        ? "Hands-free shortcuts are paused. Use F8 for the assistant or Right Ctrl to dictate."
                        : "Say a phrase on its own to run a shortcut. Test a phrase below without sending any input."
                }
            }

            Rectangle {
                objectName: "keyPhrasesRuntimeBadge"
                Accessible.role: Accessible.StaticText
                Accessible.name: page.runtimeLabel
                Behavior on color { enabled: !Theme.reducedMotion; ColorAnimation { duration: 160 } }
                implicitHeight: 30
                implicitWidth: runtimeBadgeText.implicitWidth + 24
                radius: 15
                color: page.runtimeState === "armed" ? "#D2F4EB"
                       : page.runtimeState === "error" ? "#FFF0F2"
                       : page.runtimeState.indexOf("paused") === 0 || page.runtimeState === "unavailable" ? "#FFF2DC"
                       : "#EDF2FF"
                border.width: 1
                border.color: page.runtimeState === "armed" ? "#A6E2D1"
                              : page.runtimeState === "error" ? "#F0B9C6"
                              : page.runtimeState.indexOf("paused") === 0 || page.runtimeState === "unavailable" ? "#EBD1A7"
                              : Theme.outline
                Label {
                    id: runtimeBadgeText
                    anchors.centerIn: parent
                    font.pixelSize: 11
                    font.bold: true
                    color: page.runtimeState === "armed" ? Theme.success
                           : page.runtimeState === "error" ? Theme.error
                           : page.runtimeState.indexOf("paused") === 0 || page.runtimeState === "unavailable" ? Theme.warning
                           : Theme.muted
                    text: (page.runtimeState === "armed" ? "●  " : "○  ") + page.runtimeLabel
                }
            }

            GlassButton {
                objectName: "toggleKeyPhrasesMaster"
                text: page.masterEnabled ? "Turn off listener" : "Enable wake listener"
                primary: !page.masterEnabled
                danger: page.masterEnabled
                enabled: page.supported && (page.masterEnabled || page.routeReady)
                onClicked: if (typeof page.backend.setKeyPhrasesEnabled === "function") page.backend.setKeyPhrasesEnabled(!page.masterEnabled)
            }
        }

        GlassCard {
            Layout.fillWidth: true
            tint: page.masterEnabled ? "#E4F7F3" : "#EDF3FF"
            implicitHeight: settingsCol.implicitHeight + 34

            ColumnLayout {
                id: settingsCol
                anchors.fill: parent
                anchors.margins: 17
                spacing: 11

                GlassSwitch {
                    objectName: "keyPhrasesEnabledCheck"
                    Layout.fillWidth: true
                    checked: page.masterEnabled
                    enabled: page.supported && (page.masterEnabled || page.routeReady)
                    text: "Listen for wake phrases without a hotkey"
                    onClicked: if (typeof page.backend.setKeyPhrasesEnabled === "function") page.backend.setKeyPhrasesEnabled(checked)
                }

                GlassSwitch {
                    objectName: "keyPhrasesInDictationCheck"
                    Layout.fillWidth: true
                    checked: page.inDictation
                    enabled: page.supported
                    text: "Use isolated phrases during Hold-Ctrl and Hands-Free dictation"
                    onClicked: if (typeof page.backend.saveKeyPhrasesConfig === "function") page.backend.saveKeyPhrasesConfig({inDictation: checked})
                }

                Rectangle {
                    visible: page.playbackSupported
                    Layout.fillWidth: true
                    implicitHeight: playbackRow.implicitHeight + 22
                    radius: 14
                    color: page.audioPaused ? "#FFFAEC" : "#F7FAFF"
                    border.color: page.audioPaused ? "#E9CE8E" : "#D1DEF6"
                    Behavior on color { enabled: !Theme.reducedMotion; ColorAnimation { duration: 160 } }
                    RowLayout {
                        id: playbackRow
                        anchors.fill: parent; anchors.margins: 11
                        spacing: 12
                        Rectangle {
                            implicitHeight: 38; implicitWidth: 38; radius: 12
                            color: page.audioPaused ? "#FFE8AE" : "#E0EBFF"
                            Image {
                                anchors.centerIn: parent
                                width: 22; height: 22; sourceSize.width: 38; sourceSize.height: 38
                                source: "../../assets/aurora/agent-speaker.svg"
                                Accessible.ignored: true
                            }
                        }
                        ColumnLayout {
                            Layout.fillWidth: true; spacing: 1
                            GlassSwitch {
                                objectName: "keyPhrasesPlaybackSwitch"
                                Layout.fillWidth: true
                                text: "Pause wake phrases during playback"
                                Accessible.description: playbackDetail.text
                                checked: page.pausePlayback
                                enabled: page.supported
                                onClicked: page.backend.saveKeyPhrasesConfig({pausePlayback: checked})
                            }
                            Label {
                                id: playbackDetail
                                objectName: "keyPhrasesPlaybackDetail"
                                Layout.fillWidth: true; wrapMode: Text.Wrap
                                font.pixelSize: 12; color: Theme.muted; textFormat: Text.PlainText
                                text: page.runtimeState === "paused_meter"
                                    ? "Windows output level is unavailable. Check your default sound device or turn this option off."
                                    : page.audioPaused ? "Waiting for quiet. The listener resumes automatically."
                                    : "Uses only the default Windows output level, including headphones. Playback audio is never recorded."
                            }
                        }
                    }
                }

                Rectangle { Layout.fillWidth: true; implicitHeight: 1; color: Theme.outline }

                GridLayout {
                    Layout.fillWidth: true
                    columns: page.width > 740 ? 2 : 1
                    columnSpacing: 16
                    rowSpacing: 10

                    ColumnLayout {
                        Layout.fillWidth: true
                        spacing: 4
                        Label { text: "RECOGNITION ROUTE"; font.pixelSize: 11; font.bold: true; font.letterSpacing: 0.9; color: Theme.muted }
                        GlassComboBox {
                            objectName: "keyPhrasesRouteSelector"
                            Layout.fillWidth: true
                            model: page.routeChoices
                            textRole: "label"
                            enabled: page.supported
                            currentIndex: page.indexForId(page.routeChoices, page.routeId)
                            onActivated: if (typeof page.backend.saveKeyPhrasesConfig === "function") page.backend.saveKeyPhrasesConfig({route: page.routeChoices[currentIndex].id})
                        }
                        Label {
                            Layout.fillWidth: true
                            wrapMode: Text.Wrap
                            font.pixelSize: 11
                            color: Theme.muted
                            text: page.detailForId(page.routeChoices, page.routeId)
                        }
                    }

                    ColumnLayout {
                        Layout.fillWidth: true
                        spacing: 4
                        Label { text: "TRIGGER FEEDBACK"; font.pixelSize: 11; font.bold: true; font.letterSpacing: 0.9; color: Theme.muted }
                        GlassComboBox {
                            objectName: "keyPhrasesFeedbackSelector"
                            Layout.fillWidth: true
                            model: page.feedbackChoices
                            textRole: "label"
                            enabled: page.supported
                            currentIndex: page.indexForId(page.feedbackChoices, page.feedbackId)
                            onActivated: if (typeof page.backend.saveKeyPhrasesConfig === "function") page.backend.saveKeyPhrasesConfig({feedback: page.feedbackChoices[currentIndex].id})
                        }
                        Label {
                            Layout.fillWidth: true
                            wrapMode: Text.Wrap
                            font.pixelSize: 11
                            color: Theme.muted
                            text: page.detailForId(page.feedbackChoices, page.feedbackId)
                        }
                    }

                    ColumnLayout {
                        Layout.fillWidth: true
                        spacing: 4
                        Label { text: "MATCH STRICTNESS"; font.pixelSize: 11; font.bold: true; font.letterSpacing: 0.9; color: Theme.muted }
                        GlassComboBox {
                            objectName: "keyPhrasesMatchModeSelector"
                            Layout.fillWidth: true
                            model: page.matchModeChoices
                            textRole: "label"
                            enabled: page.supported
                            currentIndex: page.indexForId(page.matchModeChoices, page.matchModeId)
                            onActivated: if (typeof page.backend.saveKeyPhrasesConfig === "function") page.backend.saveKeyPhrasesConfig({matchMode: page.matchModeChoices[currentIndex].id})
                        }
                        Label {
                            Layout.fillWidth: true
                            wrapMode: Text.Wrap
                            font.pixelSize: 11
                            color: Theme.muted
                            text: page.detailForId(page.matchModeChoices, page.matchModeId)
                        }
                    }

                    ColumnLayout {
                        Layout.fillWidth: true
                        spacing: 4
                        Label { text: "MIC GATE SENSITIVITY"; font.pixelSize: 11; font.bold: true; font.letterSpacing: 0.9; color: Theme.muted }
                        GlassComboBox {
                            objectName: "keyPhrasesSensitivitySelector"
                            Layout.fillWidth: true
                            model: page.sensitivityChoices
                            textRole: "label"
                            enabled: page.supported
                            currentIndex: page.indexForId(page.sensitivityChoices, page.sensitivityId)
                            onActivated: if (typeof page.backend.saveKeyPhrasesConfig === "function") page.backend.saveKeyPhrasesConfig({sensitivity: page.sensitivityChoices[currentIndex].id})
                        }
                        Label {
                            Layout.fillWidth: true
                            wrapMode: Text.Wrap
                            font.pixelSize: 11
                            color: Theme.muted
                            text: page.detailForId(page.sensitivityChoices, page.sensitivityId)
                        }
                    }
                }

                Label {
                    visible: page.routeNotice.length > 0
                    Layout.fillWidth: true
                    wrapMode: Text.Wrap
                    font.pixelSize: 12
                    color: page.routeReady ? Theme.muted : Theme.warning
                    text: page.routeNotice
                }
                Label {
                    visible: page.errorText.length > 0
                    Layout.fillWidth: true
                    wrapMode: Text.Wrap
                    font.pixelSize: 12
                    color: Theme.error
                    text: page.errorText
                }
                Label {
                    visible: page.statusText.length > 0 && page.errorText.length === 0
                    Layout.fillWidth: true
                    wrapMode: Text.Wrap
                    font.pixelSize: 12
                    color: Theme.accent
                    text: page.statusText
                }
            }
        }

        GlassCard {
            Layout.fillWidth: true
            tint: "#F8FAFF"
            implicitHeight: tableCol.implicitHeight + 36

            ColumnLayout {
                id: tableCol
                anchors.fill: parent
                anchors.margins: 18
                spacing: 11

                RowLayout {
                    Layout.fillWidth: true
                    spacing: 8
                    Label { text: "Phrase shortcuts"; font.pixelSize: 18; font.bold: true; color: Theme.text }
                    Rectangle {
                        implicitHeight: 24
                        implicitWidth: activeCountLabel.implicitWidth + 16
                        radius: 12
                        color: "#E8EFFF"
                        Label {
                            id: activeCountLabel
                            anchors.centerIn: parent
                            font.pixelSize: 11
                            font.bold: true
                            color: Theme.accent
                            text: page.enabledCount + " active · " + page.phrases.length + " total"
                        }
                    }
                    Item { Layout.fillWidth: true }
                    GlassButton {
                        objectName: "resetKeyPhrasesButton"
                        text: "Reset defaults"
                        implicitHeight: 36
                        leftPadding: 11
                        rightPadding: 11
                        enabled: page.supported
                        onClicked: if (typeof page.backend.resetKeyPhrases === "function") page.backend.resetKeyPhrases()
                    }
                    GlassButton {
                        objectName: "addKeyPhraseButton"
                        text: "+ Add phrase"
                        primary: true
                        implicitHeight: 36
                        leftPadding: 11
                        rightPadding: 11
                        enabled: page.supported
                        onClicked: page.startAdd()
                    }
                }

                Rectangle {
                    id: editorCard
                    objectName: "keyPhraseEditorCard"
                    visible: page.editorOpen
                    Layout.fillWidth: true
                    implicitHeight: editorFormCol.implicitHeight + 28
                    radius: 16
                    color: "#EDF3FF"
                    border.width: 1
                    border.color: "#BFD3FA"

                    ColumnLayout {
                        id: editorFormCol
                        anchors.fill: parent
                        anchors.margins: 14
                        spacing: 10

                        RowLayout {
                            Layout.fillWidth: true
                            Label {
                                text: page.editId.length > 0 ? "Edit key phrase" : "New key phrase"
                                font.pixelSize: 15
                                font.bold: true
                                color: Theme.text
                            }
                            Item { Layout.fillWidth: true }
                            GlassCheck {
                                objectName: "keyPhraseEditorEnabledCheck"
                                text: "Enabled"
                                checked: page.editEnabled
                                onClicked: page.editEnabled = checked
                            }
                        }

                        GridLayout {
                            Layout.fillWidth: true
                            columns: page.width > 740 ? 2 : 1
                            columnSpacing: 12
                            rowSpacing: 8

                            ColumnLayout {
                                Layout.fillWidth: true
                                spacing: 4
                                Label { text: "SPOKEN PHRASE"; font.pixelSize: 11; font.bold: true; color: Theme.muted }
                                TextField {
                                    id: phraseInputField
                                    objectName: "keyPhraseInput"
                                    Layout.fillWidth: true
                                    implicitHeight: 38
                                    maximumLength: 80
                                    placeholderText: "e.g. Hey Skydive, Copy this, Scroll down"
                                    color: Theme.text
                                    leftPadding: 11
                                    text: page.editPhrase
                                    onTextEdited: page.editPhrase = text
                                    background: Rectangle { color: "white"; radius: 10; border.color: phraseInputField.activeFocus ? Theme.accent : Theme.outline }
                                }
                            }

                            ColumnLayout {
                                Layout.fillWidth: true
                                spacing: 4
                                Label { text: "OPTIONAL ALIASES (COMMA-SEPARATED)"; font.pixelSize: 11; font.bold: true; color: Theme.muted }
                                TextField {
                                    id: aliasesField
                                    objectName: "keyPhraseAliasesInput"
                                    Layout.fillWidth: true
                                    implicitHeight: 38
                                    maximumLength: 240
                                    placeholderText: "e.g. hey sky dive, hay skydive"
                                    color: Theme.text
                                    leftPadding: 11
                                    text: page.editAliases
                                    onTextEdited: page.editAliases = text
                                    background: Rectangle { color: "white"; radius: 10; border.color: aliasesField.activeFocus ? Theme.accent : Theme.outline }
                                }
                            }
                        }

                        RowLayout {
                            Layout.fillWidth: true
                            spacing: 8
                            Label { text: "TARGET TYPE"; font.pixelSize: 11; font.bold: true; color: Theme.muted }
                            GlassButton {
                                objectName: "targetTypeHotkey"
                                text: "OS Hotkey"
                                implicitHeight: 32
                                primary: page.editTargetType === "hotkey"
                                onClicked: {
                                    page.editTargetType = "hotkey"
                                    if (page.editTarget.indexOf("action:") === 0 || page.editTarget.toLowerCase().indexOf("prompt:") === 0) page.editTarget = ""
                                    page.recordingShortcut = false
                                    page.validateTarget(page.editTarget)
                                }
                            }
                            GlassButton {
                                objectName: "targetTypeAction"
                                text: "CtrlSpeak Action"
                                implicitHeight: 32
                                primary: page.editTargetType === "action"
                                onClicked: {
                                    page.editTargetType = "action"
                                    page.recordingShortcut = false
                                    if (page.editTarget.indexOf("action:") !== 0) {
                                        page.editTarget = page.actionChoices[0].id
                                    }
                                    page.validateTarget(page.editTarget)
                                }
                            }
                            GlassButton {
                                objectName: "targetTypePrompt"
                                text: "Assistant Prompt"
                                implicitHeight: 32
                                primary: page.editTargetType === "prompt"
                                onClicked: {
                                    page.editTargetType = "prompt"
                                    page.recordingShortcut = false
                                    if (page.editTarget.toLowerCase().indexOf("prompt:") !== 0) {
                                        page.editTarget = ""
                                    }
                                    page.validateTarget(page.editTarget)
                                }
                            }
                        }

                        RowLayout {
                            visible: page.editTargetType === "hotkey"
                            Layout.fillWidth: true
                            spacing: 8

                            TextField {
                                id: targetHotkeyField
                                objectName: "keyPhraseTargetInput"
                                Layout.fillWidth: true
                                implicitHeight: 38
                                maximumLength: 80
                                placeholderText: "e.g. ctrl+shift+space, ctrl+c, escape, alt+tab"
                                color: Theme.text
                                leftPadding: 11
                                text: page.editTarget
                                onTextEdited: {
                                    page.editTarget = text
                                    page.validateTarget(text)
                                }
                                background: Rectangle { color: "white"; radius: 10; border.color: targetHotkeyField.activeFocus ? Theme.accent : Theme.outline }
                            }

                            GlassButton {
                                id: recordBtn
                                objectName: "recordHotkeyButton"
                                implicitHeight: 38
                                primary: page.recordingShortcut
                                text: page.recordingShortcut ? "Press shortcut…" : "Click to record"
                                Keys.priority: Keys.BeforeItem
                                Keys.onPressed: function(event) {
                                    if (!page.recordingShortcut) return
                                    event.accepted = true
                                    var combo = page.keyEventToCombo(event)
                                    if (!combo.length) return
                                    page.editTarget = combo
                                    page.recordingShortcut = false
                                    page.validateTarget(combo)
                                }
                                onClicked: {
                                    page.recordingShortcut = !page.recordingShortcut
                                    if (page.recordingShortcut) recordBtn.forceActiveFocus()
                                }
                            }
                        }

                        GlassComboBox {
                            objectName: "keyPhraseActionSelector"
                            visible: page.editTargetType === "action"
                            Layout.fillWidth: true
                            model: page.actionChoices
                            textRole: "label"
                            currentIndex: page.indexForId(page.actionChoices, page.editTarget)
                            onActivated: {
                                page.editTarget = page.actionChoices[currentIndex].id
                                page.validateTarget(page.editTarget)
                            }
                        }

                        ColumnLayout {
                            visible: page.editTargetType === "prompt"
                            Layout.fillWidth: true
                            spacing: 7

                            TextField {
                                id: promptMacroField
                                objectName: "keyPhrasePromptInput"
                                Layout.fillWidth: true
                                implicitHeight: 38
                                maximumLength: 300
                                placeholderText: "e.g. Maximize the video that is playing"
                                color: Theme.text
                                leftPadding: 11
                                text: page.editTarget.toLowerCase().indexOf("prompt:") === 0 ? page.editTarget.slice(7) : ""
                                onTextEdited: {
                                    page.editTarget = text.length > 0 ? ("prompt:" + text) : ""
                                    var body = text.trim()
                                    page.validateTarget(body.length > 0 ? ("prompt:" + body) : "")
                                }
                                background: Rectangle { color: "white"; radius: 10; border.color: promptMacroField.activeFocus ? Theme.accent : Theme.outline }
                            }

                            Flow {
                                Layout.fillWidth: true
                                spacing: 6
                                Repeater {
                                    model: [
                                        "Maximize the video that is playing",
                                        "Explain what is on my screen",
                                        "Summarize this page"
                                    ]
                                    GlassButton {
                                        required property string modelData
                                        required property int index
                                        objectName: "keyPhrasePromptExample-" + index
                                        text: modelData
                                        implicitHeight: 30
                                        leftPadding: 10; rightPadding: 10; topPadding: 3; bottomPadding: 3
                                        onClicked: {
                                            page.editTarget = "prompt:" + modelData
                                            page.validateTarget(page.editTarget)
                                        }
                                    }
                                }
                            }
                        }

                        Label {
                            objectName: "keyPhraseTargetValidationLabel"
                            visible: page.editTarget.trim().length > 0 && (!!page.targetValidation.error || !!page.targetValidation.warning || !!page.targetValidation.label)
                            Layout.fillWidth: true
                            wrapMode: Text.Wrap
                            font.pixelSize: 12
                            color: page.targetValidation.error ? Theme.error
                                   : page.targetValidation.warning ? Theme.warning
                                   : Theme.success
                            text: page.targetValidation.error
                                  ? page.targetValidation.error
                                  : page.targetValidation.warning
                                  ? "⚠  " + page.targetValidation.warning + " (" + page.targetValidation.label + ")"
                                  : "✓  " + page.targetValidation.label
                        }

                        GlassCheck {
                            objectName: "keyPhraseSingleWordFuzzyCheck"
                            visible: page.isSingleWord(page.editPhrase)
                            Layout.fillWidth: true
                            checked: page.editSingleWordFuzzy
                            text: "Allow fuzzy phonetic matching for this single-word phrase (off by default to prevent false triggers like “Mistake” → “Escape”)"
                            onClicked: page.editSingleWordFuzzy = checked
                        }

                        RowLayout {
                            Layout.fillWidth: true
                            spacing: 8
                            Item { Layout.fillWidth: true }
                            GlassButton {
                                text: "Cancel"
                                implicitHeight: 34
                                onClicked: {
                                    page.editorOpen = false
                                    page.recordingShortcut = false
                                }
                            }
                            GlassButton {
                                objectName: "saveKeyPhraseButton"
                                text: page.editId.length > 0 ? "Save changes" : "Add phrase"
                                primary: true
                                implicitHeight: 34
                                enabled: page.editPhrase.trim().length > 0 && page.editTarget.trim().length > 0 && page.targetValidation.valid !== false
                                onClicked: page.commitEdit()
                            }
                        }
                    }
                }

                Repeater {
                    model: page.phrases
                    Rectangle {
                        required property var modelData
                        required property int index
                        objectName: "keyPhraseRow-" + index
                        Layout.fillWidth: true
                        implicitHeight: rowLayout.implicitHeight + 14
                        radius: 13
                        color: modelData.enabled !== false ? "#FFFFFF" : "#F3F5FB"
                        border.width: 1
                        border.color: modelData.enabled !== false ? "#D4DFF8" : "#E2E7F4"

                        RowLayout {
                            id: rowLayout
                            anchors.fill: parent
                            anchors.leftMargin: 12
                            anchors.rightMargin: 10
                            anchors.topMargin: 7
                            anchors.bottomMargin: 7
                            spacing: 10

                            GlassCheck {
                                objectName: "keyPhraseToggle-" + index
                                checked: modelData.enabled !== false
                                enabled: page.supported
                                text: ""
                                implicitWidth: 28
                                Accessible.name: "Enable " + modelData.phrase
                                onClicked: if (typeof page.backend.toggleKeyPhrase === "function") page.backend.toggleKeyPhrase(modelData.id, checked)
                            }

                            ColumnLayout {
                                Layout.fillWidth: true
                                Layout.minimumWidth: 80
                                spacing: 1
                                Label {
                                    Layout.fillWidth: true
                                    text: "“" + modelData.phrase + "”"
                                    textFormat: Text.PlainText
                                    font.pixelSize: 13
                                    font.bold: true
                                    color: modelData.enabled !== false ? Theme.text : Theme.muted
                                    elide: Text.ElideRight
                                }
                                Label {
                                    visible: !!(modelData.aliasesText && modelData.aliasesText.length)
                                    Layout.fillWidth: true
                                    text: "Aliases: " + (modelData.aliasesText || "")
                                    textFormat: Text.PlainText
                                    font.pixelSize: 11
                                    color: Theme.muted
                                    elide: Text.ElideRight
                                }
                            }

                            Label { text: "→"; color: Theme.accent; font.pixelSize: 15; font.bold: true }

                            Rectangle {
                                readonly property bool isPromptTarget: modelData.targetType === "prompt" || String(modelData.target || "").toLowerCase().indexOf("prompt:") === 0
                                implicitHeight: 26
                                implicitWidth: Math.min(260, targetChipRow.implicitWidth + 18)
                                radius: 10
                                color: isPromptTarget ? "#EEE8FF" : modelData.targetType === "action" ? "#E3EEFF" : "#F0F4FF"
                                border.width: 1
                                border.color: isPromptTarget ? "#C7B5FA" : modelData.targetType === "action" ? "#B9D1FA" : "#CFD9F2"
                                Row {
                                    id: targetChipRow
                                    anchors.centerIn: parent
                                    spacing: 5
                                    Rectangle {
                                        visible: parent.parent.isPromptTarget
                                        width: promptBadgeTxt.implicitWidth + 8
                                        height: 16
                                        radius: 6
                                        anchors.verticalCenter: parent.verticalCenter
                                        color: "#6748CD"
                                        Text {
                                            id: promptBadgeTxt
                                            anchors.centerIn: parent
                                            text: "PROMPT"
                                            font.family: Theme.fontFamily
                                            font.pixelSize: 9
                                            font.bold: true
                                            color: "white"
                                        }
                                    }
                                    Label {
                                        id: targetChipText
                                        anchors.verticalCenter: parent.verticalCenter
                                        text: modelData.targetLabel || modelData.target
                                        textFormat: Text.PlainText
                                        font.pixelSize: 11
                                        font.weight: Font.DemiBold
                                        elide: Text.ElideRight
                                        width: Math.min(implicitWidth, parent.parent.isPromptTarget ? 185 : 230)
                                        color: parent.parent.isPromptTarget ? "#4B2DA8" : modelData.targetType === "action" ? Theme.accent : Theme.text
                                    }
                                }
                            }

                            GlassButton {
                                objectName: "keyPhraseEdit-" + index
                                text: "Edit"
                                implicitWidth: 62
                                implicitHeight: 32
                                leftPadding: 10
                                rightPadding: 10
                                enabled: page.supported
                                onClicked: page.startEdit(modelData)
                            }

                            GlassButton {
                                objectName: "keyPhraseDelete-" + index
                                text: "Delete"
                                danger: true
                                implicitWidth: 72
                                implicitHeight: 32
                                leftPadding: 10
                                rightPadding: 10
                                enabled: page.supported
                                onClicked: if (typeof page.backend.deleteKeyPhrase === "function") page.backend.deleteKeyPhrase(modelData.id)
                            }
                        }
                    }
                }
            }
        }

        GlassCard {
            Layout.fillWidth: true
            tint: "#EDF3FF"
            implicitHeight: dryRunCol.implicitHeight + 34

            ColumnLayout {
                id: dryRunCol
                anchors.fill: parent
                anchors.margins: 17
                spacing: 10

                Label { text: "Live dry-run tester"; font.pixelSize: 17; font.bold: true; color: Theme.text }
                Label {
                    Layout.fillWidth: true
                    wrapMode: Text.Wrap
                    font.pixelSize: 12
                    color: Theme.muted
                    text: "Simulate any spoken transcript to verify fuzzy matching and strict isolation before enabling. Zero hotkeys or actions are sent."
                }

                Flow {
                    Layout.fillWidth: true
                    spacing: 6
                    Repeater {
                        model: ["Hey assistant", "Hey sky dive", "Escape", "Can you escape this", "Mistake", "Scroll down", "Copy this"]
                        GlassButton {
                            required property string modelData
                            text: modelData
                            implicitHeight: 32
                            onClicked: {
                                dryRunField.text = modelData
                                page.runDryRun(modelData)
                            }
                        }
                    }
                }

                RowLayout {
                    Layout.fillWidth: true
                    spacing: 8
                    TextField {
                        id: dryRunField
                        objectName: "keyPhraseDryRunInput"
                        Layout.fillWidth: true
                        implicitHeight: 40
                        maximumLength: 160
                        placeholderText: "Type a test phrase, e.g. “Hey sky dive” or “Can you copy this please”"
                        color: Theme.text
                        leftPadding: 12
                        selectByMouse: true
                        background: Rectangle { color: "white"; radius: 10; border.color: dryRunField.activeFocus ? Theme.accent : Theme.outline }
                        onTextChanged: page.runDryRun(text)
                        onAccepted: page.runDryRun(text)
                    }
                    GlassButton {
                        objectName: "keyPhraseDryRunButton"
                        text: "Test"
                        primary: true
                        implicitHeight: 40
                        enabled: dryRunField.text.trim().length > 0
                        onClicked: page.runDryRun(dryRunField.text)
                    }
                }

                Rectangle {
                    objectName: "keyPhraseDryRunResult"
                    visible: page.dryRunResult !== null
                    Layout.fillWidth: true
                    implicitHeight: dryRunOutcomeText.implicitHeight + 18
                    radius: 12
                    color: page.dryRunResult && page.dryRunResult.matched ? "#E6F8F2" : "#FFF6E8"
                    border.width: 1
                    border.color: page.dryRunResult && page.dryRunResult.matched ? "#B2E4D3" : "#EAD0A2"

                    Label {
                        id: dryRunOutcomeText
                        anchors.fill: parent
                        anchors.margins: 9
                        wrapMode: Text.Wrap
                        textFormat: Text.PlainText
                        font.pixelSize: 12
                        font.weight: Font.DemiBold
                        color: page.dryRunResult && page.dryRunResult.matched ? Theme.success : Theme.warning
                        text: !page.dryRunResult ? ""
                              : page.dryRunResult.matched
                              ? "✓  Matched (" + (page.dryRunResult.tierLabel || "Match") + ") · “" + (page.dryRunResult.phrase || "") + "” → " + (page.dryRunResult.targetLabel || page.dryRunResult.target || "")
                              : "✕  " + (page.dryRunResult.summary || ("Rejected · " + (page.dryRunResult.reason || "No isolated match")))
                    }
                }
            }
        }

        GlassCard {
            Layout.fillWidth: true
            tint: "#F5F8FF"
            implicitHeight: activityCol.implicitHeight + 30

            ColumnLayout {
                id: activityCol
                anchors.fill: parent
                anchors.margins: 15
                spacing: 9

                RowLayout {
                    Layout.fillWidth: true
                    spacing: 8
                    Label { text: "Recent triggers & session gate"; font.pixelSize: 15; font.bold: true; color: Theme.text }
                    Rectangle {
                        implicitHeight: 22
                        implicitWidth: countBadgeText.implicitWidth + 14
                        radius: 11
                        color: "#E8EFFF"
                        Label {
                            id: countBadgeText
                            anchors.centerIn: parent
                            font.pixelSize: 11
                            color: Theme.muted
                            text: page.recentEvents.length + " recent · " + page.discardedCount + " discarded"
                        }
                    }
                    Item { Layout.fillWidth: true }
                    GlassButton {
                        objectName: "clearKeyPhraseEventsButton"
                        visible: page.activityOpen && (page.recentEvents.length > 0 || page.discardedCount > 0)
                        text: "Clear"
                        implicitHeight: 30
                        implicitWidth: 68
                        onClicked: if (typeof page.backend.clearKeyPhraseEvents === "function") page.backend.clearKeyPhraseEvents()
                    }
                    GlassButton {
                        objectName: "toggleKeyPhraseActivityButton"
                        text: page.activityOpen ? "Hide ⌃" : "Show ⌄"
                        implicitHeight: 30
                        implicitWidth: 86
                        onClicked: page.activityOpen = !page.activityOpen
                    }
                }

                ColumnLayout {
                    visible: page.activityOpen
                    Layout.fillWidth: true
                    spacing: 6

                    Label {
                        Layout.fillWidth: true
                        wrapMode: Text.Wrap
                        font.pixelSize: 11
                        color: Theme.muted
                        text: "In-memory only for this session. Raw discarded speech is never stored or logged."
                    }

                    Label {
                        visible: page.recentEvents.length === 0
                        font.pixelSize: 12
                        color: Theme.muted
                        text: "No key phrases triggered yet in this session."
                    }

                    Repeater {
                        model: page.recentEvents
                        RowLayout {
                            required property var modelData
                            Layout.fillWidth: true
                            spacing: 8
                            Label { text: modelData.time || ""; color: Theme.muted; font.pixelSize: 11; Layout.preferredWidth: 56 }
                            Label {
                                text: modelData.phrase ? ("“" + modelData.phrase + "”") : (modelData.outcome || "Discarded")
                                textFormat: Text.PlainText; font.bold: true; color: Theme.text; font.pixelSize: 12; Layout.preferredWidth: 130; elide: Text.ElideRight
                            }
                            Label {
                                text: (modelData.targetLabel || modelData.target) ? ("→ " + (modelData.targetLabel || modelData.target)) : (modelData.reason || "—")
                                textFormat: Text.PlainText; color: Theme.accent; font.pixelSize: 12; Layout.preferredWidth: 140; elide: Text.ElideRight
                            }
                            Label {
                                text: [modelData.tierLabel, modelData.source, modelData.outcome, modelData.phrase ? modelData.reason : ""].filter(v => !!v).join(" · ")
                                textFormat: Text.PlainText; color: Theme.muted; font.pixelSize: 11; Layout.fillWidth: true; elide: Text.ElideRight
                            }
                        }
                    }
                }
            }
        }

        Item { implicitHeight: 6 }
    }
}
