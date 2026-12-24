import QtQuick
import QtQuick.Controls
import QtQuick.Layouts
import "components"

Item {
    id: dock
    objectName: "assistantDock"
    property var info: ({})
    property real level: 0
    property bool inputActive: false
    property bool pickerOpen: false

    signal listen()
    signal stop()
    signal pause()
    signal submitPrompt(string text)
    signal selectEngine(string provider, string model)
    signal requestFocus()
    signal dismissFocus()
    signal layoutChanged()

    readonly property bool hearing: info.phase === "listening"
    readonly property bool working: !!info.visible && info.phase !== "result" && info.phase !== "idle"
    readonly property bool runningTask: !!info.runningTask
    readonly property string shortcut: (info.key || "f8").toUpperCase()
    readonly property string taskProvider: {
        var raw = info.taskProvider || ""
        if (raw === "openai" || raw === "gemini" || raw === "helium") return raw
        if (info.openaiTasksReady) return "openai"
        if (info.helium) return "helium"
        if (info.ai && info.ai.connected) return "gemini"
        return "openai"
    }
    readonly property string taskModel: info.taskModel || "gpt-6.1-terra"
    readonly property var taskModels: (info.taskModels && info.taskModels.length)
                                      ? info.taskModels
                                      : ["gpt-6.1-terra", "gpt-6.2-sol", "gpt-6.3-astra"]
    readonly property bool openaiReady: info.openaiTasksReady === true
    readonly property bool geminiReady: !!(info.ai && info.ai.connected)
    readonly property bool heliumReady: !!info.helium
    readonly property bool engineReady: taskProvider === "openai" ? openaiReady
                                        : taskProvider === "gemini" ? geminiReady
                                        : taskProvider === "helium" ? heliumReady
                                        : (openaiReady || geminiReady || heliumReady)
    readonly property string activeEngineLabel: taskProvider === "helium" ? "Helium"
                                                : taskProvider === "gemini" ? "Gemini"
                                                : taskModel
    readonly property bool hasNumbers: !!(info.numbers && info.numbers.length > 0)
    readonly property bool hasResultBanner: !working && (
        hasNumbers || info.phase === "result" || (!!info.visible && (!!info.message || !!info.heard))
    )
    readonly property string stepReadout: {
        if (hearing) return info.handsFree ? "Listening · Hands-free" : "Listening"
        var msg = String(info.message || "").trim()
        var stepNum = Number(info.step || 0)
        var maxSteps = Number(info.maxSteps || 0)
        if (stepNum > 0 && maxSteps > 0) {
            var prefix = "Step " + stepNum + " of " + maxSteps
            return msg ? prefix + " · " + msg : prefix
        }
        var rawTitle = String(info.title || "").trim()
        var cleanTitle = rawTitle.replace(/^Task\s*[·:-]\s*/i, "")
        if (cleanTitle && msg && msg.toLowerCase().indexOf(cleanTitle.toLowerCase()) !== 0)
            return cleanTitle + " · " + msg
        return cleanTitle || msg || "Working…"
    }
    readonly property string replyPrimary: {
        if (hasNumbers) {
            return info.numberPages > 1
                ? "Page " + info.numberPage + "/" + info.numberPages + " · Say a number or “Next page”"
                : "Say a number · Esc to hide"
        }
        var heard = String(info.heard || "").trim()
        var msg = String(info.message || "").trim()
        return heard || msg
    }
    readonly property string replySecondary: {
        if (hasNumbers) return ""
        var heard = String(info.heard || "").trim()
        var msg = String(info.message || "").trim()
        return (heard && msg && heard !== msg) ? msg : ""
    }
    readonly property bool resultIsSuccess: {
        var msg = String(info.message || "")
        return /Verified|reports completion|All steps checked|Located on screen/i.test(msg)
    }
    readonly property bool resultIsAlert: {
        var msg = String(info.message || "")
        return /stopped|failed|cancelled|interrupted|unavailable|could not|expired|rejected|limit/i.test(msg)
    }

    readonly property int preferredWidth: 688
    readonly property int preferredHeight: Math.max(74, Math.min(224, Math.ceil(contentColumn.implicitHeight) + 28))

    function focusInput() {
        pickerOpen = false
        promptField.forceActiveFocus()
        promptField.selectAll()
    }
    function clearFocus() {
        promptField.focus = false
    }
    function clearPrompt() {
        promptField.clear()
    }
    function triggerSubmit() {
        var text = promptField.text.trim()
        if (!text.length || dock.working) return
        dock.pickerOpen = false
        dock.submitPrompt(text)
    }

    onWorkingChanged: if (working) pickerOpen = false
    onPreferredHeightChanged: layoutChanged()
    onPickerOpenChanged: layoutChanged()

    Rectangle {
        anchors.fill: parent
        anchors.margins: 3
        radius: 26
        color: dock.hearing ? "#2C18CBB6" : dock.inputActive ? "#261755EB" : "#220E244E"
    }

    Rectangle {
        id: shell
        anchors.fill: parent
        anchors.margins: 6
        radius: 23
        border.width: 1.5
        border.color: dock.hearing ? "#20D3BE" : dock.inputActive ? "#4C83F7" : "#CEDBF8"
        gradient: Gradient {
            orientation: Gradient.Horizontal
            GradientStop { position: 0.0; color: "#E8F7FF" }
            GradientStop { position: 0.52; color: "#FBFCFF" }
            GradientStop { position: 1.0; color: "#EAEBFF" }
        }

        Rectangle {
            anchors.fill: parent
            anchors.margins: 1
            radius: 22
            color: "transparent"
            border.width: 1
            border.color: "#E8FFFFFF"
        }

        ColumnLayout {
            id: contentColumn
            anchors.left: parent.left
            anchors.right: parent.right
            anchors.verticalCenter: parent.verticalCenter
            anchors.leftMargin: 10
            anchors.rightMargin: 12
            spacing: 8

            RowLayout {
                Layout.fillWidth: true
                spacing: 8

                AssistantOrb {
                    Layout.preferredWidth: 38
                    Layout.preferredHeight: 38
                    pulsing: dock.working || dock.hearing || !!dock.info.handsFree
                    listening: dock.hearing
                    level: dock.level
                }

                Item {
                    Layout.fillWidth: true
                    Layout.minimumWidth: 160
                    implicitHeight: dock.working ? statusCol.implicitHeight : promptRow.implicitHeight

                    RowLayout {
                        id: promptRow
                        anchors.fill: parent
                        visible: !dock.working
                        spacing: 6

                        TextField {
                            id: promptField
                            objectName: "dockPromptInput"
                            Layout.fillWidth: true
                            implicitHeight: 36
                            maximumLength: 600
                            placeholderText: "Ask CtrlSpeak to do something…"
                            placeholderTextColor: "#63739A"
                            color: Theme.text
                            font.family: Theme.fontFamily
                            font.pixelSize: 13
                            leftPadding: 12
                            rightPadding: 10
                            selectByMouse: true
                            Accessible.name: "Ask CtrlSpeak to do something"
                            background: Rectangle {
                                radius: 13
                                color: promptField.activeFocus || dock.inputActive ? "#FFFFFF" : "#F3F7FF"
                                border.width: promptField.activeFocus || dock.inputActive ? 1.6 : 1
                                border.color: promptField.activeFocus || dock.inputActive ? Theme.accent : "#CBD7F4"
                            }
                            MouseArea {
                                anchors.fill: parent
                                propagateComposedEvents: true
                                cursorShape: Qt.IBeamCursor
                                onPressed: function(mouse) {
                                    if (!dock.inputActive) dock.requestFocus()
                                    mouse.accepted = false
                                }
                            }
                            Keys.onEscapePressed: dock.dismissFocus()
                            onAccepted: dock.triggerSubmit()
                        }

                        Button {
                            id: dockRunButton
                            objectName: "dockRunButton"
                            visible: promptField.text.trim().length > 0 || dock.inputActive
                            enabled: promptField.text.trim().length > 0 && !dock.working
                            implicitWidth: 56
                            implicitHeight: 34
                            text: "Run"
                            Accessible.name: "Run agent prompt"
                            background: Rectangle {
                                radius: 17
                                border.width: 1
                                border.color: dockRunButton.enabled ? "#276CF2" : "#D2DCF4"
                                gradient: Gradient {
                                    GradientStop { position: 0; color: !dockRunButton.enabled ? "#EAEFF9" : dockRunButton.down ? "#1952D1" : dockRunButton.hovered ? "#4A90FF" : "#3279FB" }
                                    GradientStop { position: 1; color: !dockRunButton.enabled ? "#E1E7F4" : dockRunButton.down ? "#123BB0" : "#1549DF" }
                                }
                            }
                            contentItem: Text {
                                text: "Run"
                                font.family: Theme.fontFamily
                                font.pixelSize: 12
                                font.weight: Font.DemiBold
                                color: dockRunButton.enabled ? "white" : "#8793AF"
                                horizontalAlignment: Text.AlignHCenter
                                verticalAlignment: Text.AlignVCenter
                            }
                            onClicked: dock.triggerSubmit()
                        }
                    }

                    ColumnLayout {
                        id: statusCol
                        anchors.left: parent.left
                        anchors.right: parent.right
                        anchors.verticalCenter: parent.verticalCenter
                        visible: dock.working
                        spacing: 2

                        Label {
                            objectName: "dockStatusLabel"
                            Layout.fillWidth: true
                            font.family: Theme.fontFamily
                            font.pixelSize: 13
                            font.weight: Font.DemiBold
                            color: Theme.text
                            textFormat: Text.PlainText
                            elide: Text.ElideRight
                            text: dock.stepReadout
                        }

                        Label {
                            objectName: "dockHeardLabel"
                            Layout.fillWidth: true
                            font.family: Theme.fontFamily
                            font.pixelSize: 12
                            color: Theme.muted
                            textFormat: Text.PlainText
                            elide: Text.ElideRight
                            visible: text.length > 0
                            text: dock.info.heard ? "“" + dock.info.heard + "”"
                                  : (dock.hearing ? (dock.info.message || "Say a goal or command · Esc pauses") : "")
                        }
                    }
                }

                Button {
                    id: modelPill
                    objectName: "dockModelPill"
                    enabled: !dock.working
                    implicitHeight: 32
                    implicitWidth: Math.min(164, pillRow.implicitWidth + 22)
                    leftPadding: 11
                    rightPadding: 10
                    hoverEnabled: true
                    Accessible.name: "Select agent model, current " + dock.activeEngineLabel
                    background: Rectangle {
                        radius: 16
                        color: dock.pickerOpen ? "#DCE8FF" : modelPill.hovered && modelPill.enabled ? "#E9F1FF" : "#EFF4FF"
                        border.width: 1
                        border.color: dock.pickerOpen ? Theme.accent : "#C7D6FA"
                    }
                    contentItem: RowLayout {
                        id: pillRow
                        spacing: 6
                        Rectangle {
                            Layout.preferredWidth: 7
                            Layout.preferredHeight: 7
                            radius: 3.5
                            color: dock.engineReady ? Theme.success : Theme.warning
                        }
                        Text {
                            Layout.fillWidth: true
                            text: dock.activeEngineLabel
                            font.family: Theme.fontFamily
                            font.pixelSize: 12
                            font.weight: Font.DemiBold
                            color: Theme.text
                            elide: Text.ElideRight
                            verticalAlignment: Text.AlignVCenter
                        }
                        Text {
                            visible: !dock.working
                            text: dock.pickerOpen ? "⌃" : "⌄"
                            font.family: Theme.fontFamily
                            font.pixelSize: 13
                            color: Theme.muted
                            verticalAlignment: Text.AlignVCenter
                        }
                    }
                    onClicked: if (!dock.working) dock.pickerOpen = !dock.pickerOpen
                }

                Button {
                    id: listenBtn
                    objectName: "listenAssistant"
                    implicitWidth: 78
                    implicitHeight: 34
                    visible: !dock.working && !dock.info.handsFree
                    hoverEnabled: true
                    text: "Listen"
                    Accessible.name: "Start hands-free listening"
                    background: Rectangle {
                        radius: 17
                        border.width: 1
                        border.color: "#1F5ED4"
                        gradient: Gradient {
                            GradientStop { position: 0; color: listenBtn.down ? "#1B52C6" : listenBtn.hovered ? "#3D84FA" : "#2D71EF" }
                            GradientStop { position: 1; color: listenBtn.down ? "#143EA3" : "#184CC5" }
                        }
                    }
                    contentItem: RowLayout {
                        spacing: 5
                        anchors.centerIn: parent
                        Rectangle {
                            Layout.preferredWidth: 7
                            Layout.preferredHeight: 7
                            radius: 3.5
                            color: "#7AF7E4"
                        }
                        Text {
                            text: "Listen"
                            font.family: Theme.fontFamily
                            font.pixelSize: 13
                            font.bold: true
                            color: "white"
                            verticalAlignment: Text.AlignVCenter
                        }
                    }
                    onClicked: {
                        dock.pickerOpen = false
                        dock.listen()
                    }
                }

                Button {
                    id: stopBtn
                    objectName: "dockStopButton"
                    implicitHeight: 34
                    implicitWidth: Math.max(76, stopLabel.implicitWidth + 24)
                    visible: dock.working || !!dock.info.handsFree
                    hoverEnabled: true
                    readonly property bool isStop: dock.runningTask || (dock.working && !dock.hearing)
                    text: isStop ? "Stop · Esc" : dock.info.handsFree ? "Pause · Esc" : "Cancel"
                    Accessible.name: text
                    background: Rectangle {
                        radius: 17
                        border.width: 1
                        border.color: stopBtn.isStop ? "#EAA2B4" : "#9BBDF7"
                        color: stopBtn.isStop
                               ? (stopBtn.down ? "#F9CCD8" : stopBtn.hovered ? "#FFDDE6" : "#FFE8EE")
                               : (stopBtn.down ? "#BDD6FE" : stopBtn.hovered ? "#DAE8FF" : "#CEDFFE")
                    }
                    contentItem: Text {
                        id: stopLabel
                        text: stopBtn.text
                        font.family: Theme.fontFamily
                        font.pixelSize: 12
                        font.weight: Font.DemiBold
                        color: stopBtn.isStop ? Theme.error : "#123C97"
                        horizontalAlignment: Text.AlignHCenter
                        verticalAlignment: Text.AlignVCenter
                    }
                    onClicked: dock.pause()
                }

                Button {
                    id: closeBtn
                    objectName: "dockCloseButton"
                    implicitWidth: 30
                    implicitHeight: 30
                    hoverEnabled: true
                    text: "×"
                    Accessible.name: "Stop assistant"
                    contentItem: Text {
                        text: "×"
                        horizontalAlignment: Text.AlignHCenter
                        verticalAlignment: Text.AlignVCenter
                        color: "#413C66"
                        font.pixelSize: 18
                    }
                    background: Rectangle {
                        color: closeBtn.hovered ? "#EEF3FF" : "#FFFFFF"
                        radius: 15
                        border.width: 1
                        border.color: "#D5DFFA"
                    }
                    onClicked: dock.stop()
                }
            }

            Rectangle {
                id: modelPicker
                objectName: "dockModelPicker"
                visible: dock.pickerOpen && !dock.working
                Layout.fillWidth: true
                implicitHeight: pickerFlow.implicitHeight + 12
                radius: 14
                color: "#EFF4FF"
                border.width: 1
                border.color: "#CFDDFB"

                Flow {
                    id: pickerFlow
                    anchors.fill: parent
                    anchors.margins: 6
                    spacing: 6

                    Repeater {
                        model: dock.taskModels
                        Button {
                            id: modelChip
                            required property string modelData
                            readonly property bool selected: dock.taskProvider === "openai" && dock.taskModel === modelData
                            objectName: "dockModelOption-" + modelData
                            implicitHeight: 28
                            implicitWidth: chipText.implicitWidth + 20
                            hoverEnabled: true
                            text: modelData
                            background: Rectangle {
                                radius: 14
                                color: modelChip.selected ? Theme.accent : modelChip.hovered ? "#E0EBFF" : "#FFFFFF"
                                border.width: 1
                                border.color: modelChip.selected ? Theme.accent : "#C8D7F8"
                            }
                            contentItem: Text {
                                id: chipText
                                text: modelChip.modelData
                                font.family: Theme.fontFamily
                                font.pixelSize: 12
                                font.weight: modelChip.selected ? Font.DemiBold : Font.Medium
                                color: modelChip.selected ? "white" : Theme.text
                                horizontalAlignment: Text.AlignHCenter
                                verticalAlignment: Text.AlignVCenter
                            }
                            onClicked: {
                                dock.pickerOpen = false
                                dock.selectEngine("openai", modelChip.modelData)
                            }
                        }
                    }

                    Button {
                        id: geminiChip
                        objectName: "dockModelOption-gemini"
                        readonly property bool selected: dock.taskProvider === "gemini"
                        implicitHeight: 28
                        implicitWidth: geminiChipText.implicitWidth + 20
                        hoverEnabled: true
                        text: "Gemini"
                        background: Rectangle {
                            radius: 14
                            color: geminiChip.selected ? Theme.accent : geminiChip.hovered ? "#E0EBFF" : "#FFFFFF"
                            border.width: 1
                            border.color: geminiChip.selected ? Theme.accent : "#C8D7F8"
                        }
                        contentItem: Text {
                            id: geminiChipText
                            text: "Gemini"
                            font.family: Theme.fontFamily
                            font.pixelSize: 12
                            font.weight: geminiChip.selected ? Font.DemiBold : Font.Medium
                            color: geminiChip.selected ? "white" : (dock.geminiReady ? Theme.text : Theme.muted)
                            horizontalAlignment: Text.AlignHCenter
                            verticalAlignment: Text.AlignVCenter
                        }
                        onClicked: {
                            dock.pickerOpen = false
                            dock.selectEngine("gemini", "")
                        }
                    }

                    Button {
                        id: heliumChip
                        objectName: "dockModelOption-helium"
                        readonly property bool selected: dock.taskProvider === "helium"
                        implicitHeight: 28
                        implicitWidth: heliumChipText.implicitWidth + 20
                        hoverEnabled: true
                        text: "Helium"
                        background: Rectangle {
                            radius: 14
                            color: heliumChip.selected ? Theme.accent : heliumChip.hovered ? "#E0EBFF" : "#FFFFFF"
                            border.width: 1
                            border.color: heliumChip.selected ? Theme.accent : "#C8D7F8"
                        }
                        contentItem: Text {
                            id: heliumChipText
                            text: "Helium"
                            font.family: Theme.fontFamily
                            font.pixelSize: 12
                            font.weight: heliumChip.selected ? Font.DemiBold : Font.Medium
                            color: heliumChip.selected ? "white" : (dock.heliumReady ? Theme.text : Theme.muted)
                            horizontalAlignment: Text.AlignHCenter
                            verticalAlignment: Text.AlignVCenter
                        }
                        onClicked: {
                            dock.pickerOpen = false
                            dock.selectEngine("helium", "")
                        }
                    }

                    Label {
                        visible: !dock.engineReady
                        height: 28
                        verticalAlignment: Text.AlignVCenter
                        leftPadding: 4
                        font.family: Theme.fontFamily
                        font.pixelSize: 11
                        color: Theme.warning
                        text: dock.taskProvider === "openai"
                              ? "Save OpenAI key in System"
                              : "Configure in Commands → Google AI"
                    }
                }
            }

            Rectangle {
                id: resultRow
                objectName: "dockResultRow"
                visible: dock.hasResultBanner && dock.replyPrimary.length > 0
                Layout.fillWidth: true
                implicitHeight: replyCol.implicitHeight + 14
                radius: 13
                color: dock.resultIsSuccess ? "#EBF8F4" : dock.resultIsAlert ? "#FFF2F4" : "#F2F6FF"
                border.width: 1
                border.color: dock.resultIsSuccess ? "#BCE6D8" : dock.resultIsAlert ? "#F3C3CE" : "#D3DFF9"

                RowLayout {
                    anchors.fill: parent
                    anchors.leftMargin: 11
                    anchors.rightMargin: 11
                    anchors.topMargin: 7
                    anchors.bottomMargin: 7
                    spacing: 8

                    Rectangle {
                        Layout.preferredWidth: 18
                        Layout.preferredHeight: 18
                        Layout.alignment: Qt.AlignTop
                        Layout.topMargin: 1
                        radius: 9
                        color: dock.resultIsSuccess ? "#CBEFE3" : dock.resultIsAlert ? "#FDD8E0" : "#DCE7FF"
                        Text {
                            anchors.centerIn: parent
                            text: dock.resultIsSuccess ? "✓" : dock.resultIsAlert ? "!" : "·"
                            font.family: Theme.fontFamily
                            font.pixelSize: 11
                            font.bold: true
                            color: dock.resultIsSuccess ? Theme.success : dock.resultIsAlert ? Theme.error : Theme.accent
                        }
                    }

                    ColumnLayout {
                        id: replyCol
                        Layout.fillWidth: true
                        spacing: 2

                        Label {
                            objectName: "dockReplyText"
                            Layout.fillWidth: true
                            font.family: Theme.fontFamily
                            font.pixelSize: 13
                            font.weight: Font.Medium
                            color: Theme.text
                            textFormat: Text.PlainText
                            wrapMode: Text.Wrap
                            maximumLineCount: 3
                            elide: Text.ElideRight
                            text: dock.replyPrimary
                        }

                        Label {
                            objectName: "dockReplyMeta"
                            visible: dock.replySecondary.length > 0
                            Layout.fillWidth: true
                            font.family: Theme.fontFamily
                            font.pixelSize: 12
                            color: Theme.muted
                            textFormat: Text.PlainText
                            elide: Text.ElideRight
                            text: dock.replySecondary
                        }
                    }
                }
            }
        }
    }
}
