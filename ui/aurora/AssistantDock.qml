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
    property bool copiedFeedback: false

    signal listen()
    signal stop()
    signal pause(int requestNumber)
    signal submitPrompt(string text)
    signal selectEngine(string provider, string model)
    signal selectRoute(string routeId, string mode)
    signal dismissFallbackNotice()
    signal dismissVisionNotice()
    signal requestFocus()
    signal dismissFocus()
    signal clearConversation()
    signal clearAnnotations()
    signal clearQueue()
    signal copyReply(string text)
    signal readReply()
    signal guideAction(string action)
    signal askOnlyRequested(bool enabled)
    signal overrideListening(string initialText)
    signal startListeningFromInput()
    signal dragStarted()
    signal dragMoved()
    signal dragEnded()
    signal resetAnchor()
    signal layoutChanged()

    readonly property bool hearing: info.phase === "listening"
    readonly property bool micPending: hearing && !!info.micPending
    readonly property bool reducedMotion: !!info.reducedMotion
    readonly property bool timedFollowup: hearing && !!info.followupActive
    readonly property bool userSpeaking: hearing && !!info.voiceDetected
    readonly property bool reading: !!info.readingReply
    readonly property bool askOnly: !!info.askOnly
    readonly property bool guiding: !!info.guideActive
    readonly property int guideStep: Number(info.guideStep || 0)
    readonly property int guideCount: Number(info.guideCount || 0)
    readonly property bool guideComplete: !!info.guideComplete
    readonly property bool guideReview: guideStep < guideCount
    readonly property string guideNotice: String(info.guideNotice || "")

    component GuideButton: GlassButton {
        implicitHeight: 31
        implicitWidth: Math.max(66, contentItem.implicitWidth + 24)
        leftPadding: 10; rightPadding: 10
        topPadding: 3; bottomPadding: 3
        font.pixelSize: 12
    }
    readonly property int remaining: Math.max(0, Math.min(12, Number(info.followupSeconds || 0)))
    readonly property bool working: !!info.visible && info.phase !== "result" && info.phase !== "idle"
    readonly property bool runningTask: !!info.runningTask
    readonly property string shortcut: (info.key || "f8").toUpperCase()
    readonly property string replyKind: String(info.replyKind || "")
    readonly property bool awaitingReply: !!info.awaitingReply || replyKind === "question"
    readonly property bool pausedTask: !!info.pausedTask || replyKind === "paused"
    readonly property bool persistentCard: !!info.persistentCard || replyKind === "question" || replyKind === "reply" || replyKind === "paused"
    readonly property bool hasConversation: !!info.hasConversation || persistentCard
    readonly property int conversationTurns: Number(info.conversationTurns || 0)
    readonly property string agentReply: String(info.agentReply || "").trim()

    // A local view only. Browsing a card never changes the pending question.
    readonly property var earlierReplies: info.earlierReplies || []
    readonly property bool canBrowse: earlierReplies.length > 0 && agentReply.length > 0
        && !working && !reading && !guiding && !hasNumbers && !info.followupActive
        && (replyKind === "reply" || replyKind === "question" || replyKind === "done" || replyKind === "paused")
    readonly property int requestSerial: Number(info.number || 0)
    property int replyOffset: 0
    readonly property bool browsing: canBrowse && replyOffset > 0 && replyOffset <= earlierReplies.length
    function browseReply(offset) {
        replyOffset = canBrowse ? Math.max(0, Math.min(earlierReplies.length, offset)) : 0
    }
    onCanBrowseChanged: if (!canBrowse) replyOffset = 0
    onRequestSerialChanged: replyOffset = 0
    onAgentReplyChanged: replyOffset = 0
    onReplyOffsetChanged: {
        if (!reducedMotion && turnTransition) turnTransition.restart()
    }

    readonly property string promptPlaceholder: {
        if (guiding) return "Ask about this step…"
        if (askOnly) return awaitingReply ? "Answer the question…" : "Ask about your screen…"
        if (awaitingReply) return "Reply to CtrlSpeak…"
        if (pausedTask) return "Continue or steer…"
        if (replyKind === "reply" || replyKind === "done") return "Ask a follow-up…"
        return "Describe a task…"
    }

    readonly property string taskProvider: {
        var eff = info.effectiveTaskProvider || ""
        if (eff === "openai" || eff === "gemini" || eff === "helium") return eff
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
    readonly property string agentRouteId: String(info.agentRouteId || "")
    readonly property string agentRouteLabel: String(info.agentRouteLabel || "")
    readonly property string agentModelLabel: String(info.agentModelLabel || "")
    readonly property string agentRoutingMode: String(info.agentRoutingMode || "auto")
    readonly property var agentRoutes: info.agentRoutes || []
    readonly property string fallbackNotice: String(info.fallbackNotice || "").trim()
    readonly property bool hasFallbackNotice: fallbackNotice.length > 0
    readonly property string visionNotice: String(info.visionNotice || "").trim()
    property string dismissedVisionNotice: ""
    readonly property bool hasVisionNotice: visionNotice.length > 0 && visionNotice !== dismissedVisionNotice
    onVisionNoticeChanged: if (visionNotice.length === 0) dismissedVisionNotice = ""
    readonly property bool engineReady: agentRouteId.length > 0 ? true
                                        : taskProvider === "openai" ? openaiReady
                                        : taskProvider === "gemini" ? geminiReady
                                        : taskProvider === "helium" ? heliumReady
                                        : (openaiReady || geminiReady || heliumReady)
    readonly property string activeEngineLabel: {
        if (agentRouteId.length > 0 && agentRouteLabel.length > 0) {
            return agentModelLabel.length > 0 ? (agentRouteLabel + " · " + agentModelLabel) : agentRouteLabel
        }
        return taskProvider === "helium" ? "Helium"
               : taskProvider === "gemini" ? "Gemini"
               : taskModel
    }
    readonly property bool hasNumbers: !!(info.numbers && info.numbers.length > 0)
    readonly property bool hasAnnotations: !!(info.annotations && info.annotations.length > 0)
    readonly property int pinnedAnnotationCount: Number(info.pinnedAnnotationCount || 0)
    readonly property bool hasPinnedAnnotations: !!info.hasPinnedAnnotations || pinnedAnnotationCount > 0
    readonly property var queuedPrompts: (info.queuedPrompts && info.queuedPrompts.length) ? info.queuedPrompts : []
    readonly property int queuedCount: Math.max(Number(info.queuedCount || 0), queuedPrompts.length)
    readonly property bool hasQueuedPrompts: queuedCount > 0
    readonly property bool liveWhileWorking: working && runningTask && !hearing && !!info.handsFree
    readonly property int batchStep: Number(info.batchStep || 0)
    readonly property int batchTotal: Number(info.batchTotal || 0)
    readonly property string batchLabel: String(info.batchLabel || "").trim()
    readonly property bool hasBatch: batchTotal > 1 && batchStep > 0
    readonly property string taskPhase: String(info.taskPhase || "")
    readonly property bool taskActivity: working && runningTask && !hearing &&
        (info.phase === "checking" || info.phase === "aiming") &&
        ["look", "plan", "act", "check"].indexOf(taskPhase) !== -1
    readonly property int taskSeconds: Math.max(0, Number(info.taskSeconds || 0))
    readonly property string taskTime: taskSeconds < 60 ? taskSeconds + "s"
        : Math.floor(taskSeconds / 60) + "m " + (taskSeconds % 60) + "s"
    readonly property string taskPosition: {
        if (askOnly) return "Ask only · No input"
        if (guiding) return "Guide · No input"
        let n = Math.max(1, Number(info.step || 1))
        return "Step " + n + (hasBatch ? " · Action " + batchStep + "/" + batchTotal : "")
    }
    readonly property string elevatedNotice: String(info.elevatedNotice || "").trim()
    readonly property bool hasElevatedNotice: elevatedNotice.length > 0
    readonly property bool hasResultBanner: (hearing && persistentCard) || (!working && (
        hasNumbers || persistentCard
        || (!!info.visible && (!!info.message || !!info.heard || agentReply.length > 0))
    ))
    readonly property string stepReadout: {
        if (micPending) return "Stopping speech… Mic paused"
        if (taskActivity) return String(info.message || "Working")
        if (askOnly && !hearing) return "Ask only  ·  " + (info.message || "Reading the screen…")
        if (guiding && !hearing) return "Guide  ·  " + (info.message || "Checking the screen…")
        if (userSpeaking) return "Listening to you…"
        if (timedFollowup) return "Listening for your reply  ·  " + remaining + "s"
        if (hearing) return info.handsFree ? "Listening · Hands-free" : "Listening"
        var msg = String(info.message || "").trim()
        var stepNum = Number(info.step || 0)
        var maxSteps = Number(info.maxSteps || 0)
        if (hasBatch) {
            var lbl = batchLabel
            if (lbl.length > 0 && lbl.charAt(lbl.length - 1) !== "…" && lbl.charAt(lbl.length - 1) !== ".")
                lbl = lbl + "…"
            var batchPart = "Action " + batchStep + "/" + batchTotal + (lbl ? " · " + lbl : "")
            return stepNum > 0 ? ("Step " + stepNum + " · " + batchPart) : batchPart
        }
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
        if (browsing) return String(earlierReplies[replyOffset - 1] || "")
        if (hasNumbers) {
            return info.numberPages > 1
                ? "Page " + info.numberPage + "/" + info.numberPages + " · Say a number or “Next page”"
                : "Say a number · Esc to hide"
        }
        if (agentReply.length > 0) return agentReply
        var heard = String(info.heard || "").trim()
        var msg = String(info.message || "").trim()
        return heard || msg
    }
    readonly property string replySecondary: {
        if (browsing) return "Earlier response · Typing continues the latest exchange"
        if (hasNumbers) return ""
        var msg = String(info.message || "").trim()
        if (reading) return "Reading aloud · Mic paused"
        if (guiding) return guideComplete ? "Visible evidence found" : guideReview
                ? "Viewing a previous hint" : "You control the mouse and keyboard"
        if (micPending) return "Wait for Listening or choose Type"
        if (hearing && persistentCard) return "Speak now or choose Type"
        if (askOnly) return "No clicks or typing · Follow-ups stay in Ask only"
        if (awaitingReply) return msg && msg !== replyPrimary ? msg : "Waiting for your reply · Type above or × to clear"
        if (pausedTask) return msg && msg !== replyPrimary ? msg : "Paused · Type above to continue or steer, or × to clear"
        if (replyKind === "reply") {
            return conversationTurns > 1
                ? "Screen Q&A · Follow-up ready"
                : "Screen Q&A · Ask a follow-up or copy"
        }
        return (replyPrimary && msg && replyPrimary !== msg) ? msg : ""
    }
    readonly property string cardBadgeLabel: {
        if (browsing) return "HISTORY"
        if (guiding) return guideComplete ? "GUIDE COMPLETE" : guideStep ? "GUIDE  ·  STEP " + guideStep : "GUIDE"
        if (askOnly) return awaitingReply ? "QUESTION" : "ASK ONLY"
        if (awaitingReply) return "QUESTION"
        if (pausedTask) return "PAUSED"
        if (replyKind === "reply") return "REPLY"
        return ""
    }
    readonly property bool resultIsSuccess: {
        if (awaitingReply || pausedTask || replyKind === "reply") return false
        var msg = String(info.message || "")
        return replyKind === "done" || /Verified|reports completion|All steps checked|Located on screen/i.test(msg)
    }
    readonly property bool resultIsAlert: {
        if (awaitingReply || pausedTask || replyKind === "reply") return false
        var msg = String(info.message || "")
        return /stopped|failed|cancelled|interrupted|unavailable|could not|expired|rejected|limit/i.test(msg)
    }

    readonly property var promptHistory: (info.promptHistory && info.promptHistory.length) ? info.promptHistory : []
    readonly property string lastPrompt: String(info.lastPrompt || (promptHistory.length ? promptHistory[promptHistory.length - 1] : "")).trim()
    readonly property bool canRetryResult: !working && !guiding && !hasNumbers && !browsing
                                           && (resultIsAlert || replyKind === "done" || pausedTask)
                                           && lastPrompt.length > 0
    readonly property bool canFollowUpResult: !working && !guiding && !hasNumbers && !browsing
                                              && !inputActive
                                              && (replyKind === "reply" || replyKind === "done" || awaitingReply || pausedTask)
    property int historyIndex: -1
    property string historyDraft: ""
    property bool _applyingHistory: false

    readonly property int preferredWidth: 688
    readonly property int preferredHeight: Math.max(74, Math.min(300, Math.ceil(contentColumn.implicitHeight) + 28))

    function resetHistoryNavigation() {
        historyIndex = -1
        historyDraft = ""
    }

    function navigateHistory(delta) {
        if (dock.working || dock.pickerOpen || dock.promptHistory.length === 0) return false
        var list = dock.promptHistory
        if (delta < 0) {
            if (historyIndex === -1) {
                historyDraft = promptField.text
                historyIndex = list.length - 1
            } else if (historyIndex > 0) {
                historyIndex = historyIndex - 1
            }
            _applyingHistory = true
            promptField.text = String(list[historyIndex] || "")
            promptField.cursorPosition = promptField.text.length
            _applyingHistory = false
            return true
        }
        if (delta > 0) {
            if (historyIndex === -1) return false
            _applyingHistory = true
            if (historyIndex < list.length - 1) {
                historyIndex = historyIndex + 1
                promptField.text = String(list[historyIndex] || "")
            } else {
                historyIndex = -1
                promptField.text = historyDraft
            }
            promptField.cursorPosition = promptField.text.length
            _applyingHistory = false
            return true
        }
        return false
    }

    function focusInput() {
        pickerOpen = false
        promptField.forceActiveFocus()
        if (promptField.text.length > 0) promptField.cursorPosition = promptField.text.length
    }
    function seedPrompt(text) {
        pickerOpen = false
        resetHistoryNavigation()
        promptField.text = String(text || "")
        promptField.forceActiveFocus()
        promptField.cursorPosition = promptField.text.length
    }
    function clearFocus() {
        promptField.focus = false
    }
    function clearPrompt() {
        resetHistoryNavigation()
        promptField.clear()
    }
    function triggerSubmit() {
        if (dock.working) return
        dock.replyOffset = 0
        var text = promptField.text.trim()
        if (!text.length) {
            if (!dock.info.handsFree) {
                dock.pickerOpen = false
                dock.startListeningFromInput()
            }
            return
        }
        dock.pickerOpen = false
        dock.resetHistoryNavigation()
        dock.submitPrompt(text)
    }

    onAskOnlyChanged: if (!askOnly) clearPrompt()
    onWorkingChanged: if (working) pickerOpen = false
    onPreferredHeightChanged: layoutChanged()
    onPickerOpenChanged: layoutChanged()
    onReplyPrimaryChanged: {
        copiedFeedback = false
        if (replyScroll) replyScroll.contentY = 0
    }

    Timer {
        id: copiedTimer
        interval: 1600
        repeat: false
        onTriggered: dock.copiedFeedback = false
    }

    Keys.onPressed: function(event) {
        if (event.key === Qt.Key_Escape && dock.hasAnnotations) {
            event.accepted = true
            dock.clearAnnotations()
            return
        }
        if (dock.hearing && event.text && event.text.length > 0
                && !(event.modifiers & (Qt.ControlModifier | Qt.AltModifier | Qt.MetaModifier))
                && event.key !== Qt.Key_Escape && event.key !== Qt.Key_Return && event.key !== Qt.Key_Enter) {
            event.accepted = true
            dock.overrideListening(event.text)
        }
    }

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
        border.color: dock.hearing ? "#20C1B2" : dock.inputActive ? "#4C83F7" : "#CEDBF8"
        Behavior on border.color { enabled: !dock.reducedMotion; ColorAnimation { duration: 140 } }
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

        MouseArea {
            id: shellDragArea
            anchors.fill: parent
            acceptedButtons: Qt.LeftButton
            cursorShape: pressed ? Qt.ClosedHandCursor : Qt.ArrowCursor
            onPressed: dock.dragStarted()
            onPositionChanged: if (pressed) dock.dragMoved()
            onReleased: dock.dragEnded()
            onCanceled: dock.dragEnded()
        }

        ColumnLayout {
            id: contentColumn
            anchors.left: parent.left
            anchors.right: parent.right
            anchors.verticalCenter: parent.verticalCenter
            anchors.leftMargin: 8
            anchors.rightMargin: 12
            spacing: 8

            RowLayout {
                Layout.fillWidth: true
                spacing: 8

                Item {
                    id: dragGrip
                    objectName: "dockDragHandle"
                    Layout.preferredWidth: 14
                    Layout.preferredHeight: 32
                    Accessible.role: Accessible.Grip
                    Accessible.name: "Drag to move Agent Bar. Double-click to reset position."

                    Grid {
                        anchors.centerIn: parent
                        columns: 2
                        rowSpacing: 4
                        columnSpacing: 3
                        Repeater {
                            model: 6
                            Rectangle {
                                width: 3
                                height: 3
                                radius: 1.5
                                color: gripArea.pressed ? Theme.accent : gripArea.containsMouse ? "#6E84B8" : "#9BAAD0"
                            }
                        }
                    }

                    MouseArea {
                        id: gripArea
                        anchors.fill: parent
                        hoverEnabled: true
                        acceptedButtons: Qt.LeftButton
                        cursorShape: pressed ? Qt.ClosedHandCursor : Qt.OpenHandCursor
                        onPressed: dock.dragStarted()
                        onPositionChanged: if (pressed) dock.dragMoved()
                        onReleased: dock.dragEnded()
                        onCanceled: dock.dragEnded()
                        onDoubleClicked: dock.resetAnchor()
                    }
                }

                AssistantOrb {
                    Layout.preferredWidth: 38
                    Layout.preferredHeight: 38
                    pulsing: !dock.reducedMotion && (dock.working || dock.reading || !!dock.info.handsFree)
                    listening: dock.hearing && !dock.micPending
                    level: dock.level
                }

                Item {
                    Layout.fillWidth: true
                    Layout.minimumWidth: dock.width >= 640 ? 92 : 62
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
                            Layout.minimumWidth: 0
                            // Qt sizes the field from the hint. Keep that hint independent of geometry.
                            placeholderText: dock.promptPlaceholder
                            placeholderTextColor: "#63739A"
                            color: Theme.text
                            font.family: Theme.fontFamily
                            font.pixelSize: 13
                            leftPadding: 12
                            rightPadding: 10
                            selectByMouse: true
                            Accessible.name: dock.promptPlaceholder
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
                            Keys.onEscapePressed: {
                                if (dock.hasAnnotations) dock.clearAnnotations()
                                dock.dismissFocus()
                            }
                            onAccepted: dock.triggerSubmit()
                            Keys.onPressed: function(event) {
                                if (dock.canBrowse && (event.modifiers & Qt.AltModifier)
                                        && (event.key === Qt.Key_Up || event.key === Qt.Key_Down)) {
                                    dock.browseReply(dock.replyOffset + (event.key === Qt.Key_Up ? 1 : -1))
                                    event.accepted = true
                                    return
                                }
                                if (!(event.modifiers & (Qt.ControlModifier | Qt.AltModifier | Qt.MetaModifier | Qt.ShiftModifier))
                                        && (event.key === Qt.Key_Up || event.key === Qt.Key_Down)) {
                                    if (dock.navigateHistory(event.key === Qt.Key_Up ? -1 : 1)) {
                                        event.accepted = true
                                    }
                                }
                            }
                            onTextEdited: {
                                dock.replyOffset = 0
                                if (!dock._applyingHistory) dock.resetHistoryNavigation()
                                if (dock.hearing && promptField.text.length > 0)
                                    dock.overrideListening(promptField.text)
                            }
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

                        RowLayout {
                            Layout.fillWidth: true
                            spacing: 6

                            Label {
                                objectName: "dockStatusLabel"
                                Layout.fillWidth: true
                                Layout.minimumWidth: 0
                                font.family: Theme.fontFamily
                                font.pixelSize: 13
                                font.weight: Font.DemiBold
                                color: Theme.text
                                textFormat: Text.PlainText
                                elide: Text.ElideRight
                                text: dock.stepReadout
                                Accessible.name: dock.taskActivity
                                    ? dock.stepReadout + ", " + dock.taskPosition : text
                            }
                            Label {
                                objectName: "dockTaskClock"
                                visible: dock.taskActivity && statusCol.width >= 178
                                font.family: Theme.fontFamily
                                font.pixelSize: 11
                                font.weight: Font.Medium
                                color: "#435B85"
                                text: dock.taskTime
                                Accessible.name: "Elapsed time " + dock.taskSeconds + " seconds"
                            }
                        }

                        RowLayout {
                            id: activityRow
                            objectName: "dockTaskPhases"
                            Layout.fillWidth: true
                            visible: dock.taskActivity
                            spacing: 5
                            readonly property bool compact: statusCol.width < (dock.hasBatch ? 300 : 236)
                            readonly property bool readOnly: dock.guiding || dock.askOnly
                            readonly property var phaseList: readOnly
                                ? ["look", "plan"] : ["look", "plan", "act", "check"]
                            readonly property var captions: readOnly
                                ? ["Read", dock.guiding ? "Guide" : "Answer"] : ["Look", "Plan", "Act", "Check"]
                            Accessible.role: Accessible.StaticText
                            Accessible.name: "Current stage, " + (captions[phaseList.indexOf(dock.taskPhase)] || "Working")
                            Row {
                                Layout.alignment: Qt.AlignVCenter
                                visible: statusCol.width >= 176
                                spacing: 3
                                Repeater {
                                    model: activityRow.phaseList
                                    delegate: Rectangle {
                                        required property string modelData
                                        required property int index
                                        readonly property bool current: dock.taskPhase === modelData
                                        implicitWidth: activityRow.compact ? (current ? 15 : 6) : phaseText.implicitWidth + 10
                                        implicitHeight: activityRow.compact ? 6 : 17
                                        radius: height / 2
                                        color: current ? "#235CD4" : (activityRow.compact ? "#AEC4E6" : "#EAF0FF")
                                        Accessible.ignored: true
                                        Behavior on color {
                                            enabled: !dock.reducedMotion && dock.taskActivity
                                            ColorAnimation { duration: 110 }
                                        }
                                        Label {
                                            id: phaseText
                                            anchors.centerIn: parent
                                            visible: !activityRow.compact
                                            text: activityRow.captions[index] || ""
                                            color: parent.current ? "#FFFFFF" : "#415581"
                                            font.family: Theme.fontFamily
                                            font.pixelSize: 10
                                            font.weight: Font.DemiBold
                                            Accessible.ignored: true
                                        }
                                    }
                                }
                            }
                            Label {
                                objectName: "dockTaskPosition"
                                Layout.fillWidth: true
                                Layout.minimumWidth: 0
                                horizontalAlignment: Text.AlignRight
                                font.family: Theme.fontFamily
                                font.pixelSize: 11
                                color: "#425B86"
                                elide: Text.ElideRight
                                text: dock.taskPosition
                                Accessible.ignored: true
                            }
                        }

                        Label {
                            objectName: "dockHeardLabel"
                            Layout.fillWidth: true
                            font.family: Theme.fontFamily
                            font.pixelSize: 12
                            color: Theme.muted
                            textFormat: Text.PlainText
                            elide: Text.ElideRight
                            visible: !dock.taskActivity && text.length > 0
                            text: dock.taskActivity ? "" : dock.micPending ? "Esc cancels"
                                  : dock.hearing && dock.persistentCard ? "Esc stops the microphone"
                                  : dock.info.heard ? "“" + dock.info.heard + "”"
                                  : (dock.hearing ? ((dock.info.message || "Esc pauses") + " · Click Type to type instead") : "")
                        }
                        RowLayout {
                            objectName: "dockListeningWhileWorkingRow"
                            visible: dock.liveWhileWorking
                            Layout.fillWidth: true
                            spacing: 6
                            Rectangle {
                                width: 7; height: 7; radius: 3.5
                                color: "#14B8A6"
                            }
                            Label {
                                Layout.fillWidth: true
                                Layout.minimumWidth: 0
                                font.family: Theme.fontFamily
                                font.pixelSize: 11
                                font.weight: Font.Medium
                                color: "#0D6E64"
                                elide: Text.ElideRight
                                text: "Listening · say next task to queue"
                            }
                        }
                    }

                    Rectangle {
                        objectName: "dockFollowupMeter"
                        anchors.top: statusCol.bottom
                        anchors.topMargin: 3
                        width: parent.width
                        height: 3; radius: 1.5
                        visible: dock.timedFollowup && !dock.userSpeaking
                        color: "#C7E5EA"
                        Accessible.role: Accessible.ProgressBar
                        Accessible.name: "Voice reply time remaining, " + dock.remaining + " seconds"
                        Rectangle {
                            height: parent.height
                            width: parent.width * dock.remaining / 12
                            radius: 1.5
                            gradient: Gradient {
                                orientation: Gradient.Horizontal
                                GradientStop { position: 0; color: "#256AF5" }
                                GradientStop { position: 1; color: "#00A78A" }
                            }
                            Behavior on width { enabled: !dock.reducedMotion && dock.timedFollowup; NumberAnimation { duration: 210; easing.type: Easing.OutCubic } }
                        }
                    }
                    MouseArea {
                        anchors.fill: statusCol
                        visible: dock.hearing
                        cursorShape: Qt.IBeamCursor
                        onPressed: dock.overrideListening("")
                    }
                }

                Button {
                    id: typeOverrideBtn
                    objectName: "dockTypeOverrideButton"
                    visible: dock.hearing
                    implicitHeight: 32
                    implicitWidth: typeOverrideLabel.implicitWidth + 20
                    hoverEnabled: true
                    text: "Type"
                    Accessible.name: "Stop listening and type instead"
                    background: Rectangle {
                        radius: 16
                        color: typeOverrideBtn.down ? "#DDE9FF" : typeOverrideBtn.hovered ? "#EDF3FF" : "#FFFFFF"
                        border.width: 1
                        border.color: "#BFD2FA"
                    }
                    contentItem: Text {
                        id: typeOverrideLabel
                        text: "Type"
                        font.family: Theme.fontFamily
                        font.pixelSize: 12
                        font.weight: Font.DemiBold
                        color: Theme.text
                        horizontalAlignment: Text.AlignHCenter
                        verticalAlignment: Text.AlignVCenter
                    }
                    onPressed: dock.overrideListening("")
                }

                GuideButton {
                    objectName: "dockAskOnlyButton"
                    visible: !dock.working && !dock.pickerOpen && !dock.guiding &&
                             (dock.askOnly || (!!dock.info.tasks && !dock.hasConversation && !dock.hasAnnotations &&
                              !promptField.text.length && dock.width >= 640))
                    text: dock.askOnly ? "End Ask" : "Ask only"
                    primary: dock.askOnly
                    Accessible.name: dock.askOnly ? "End Ask only and clear the conversation" : "Ask about your screen without sending input"
                    Accessible.description: "CtrlSpeak can read the screen and answer questions. You control the apps."
                    onClicked: dock.askOnlyRequested(!dock.askOnly)
                }

                GuideButton {
                    objectName: "dockStartGuideButton"
                    visible: !dock.working && !dock.askOnly && !dock.hasConversation && !dock.hasAnnotations && !!dock.info.tasks
                             && !promptField.text.length && !dock.pickerOpen && dock.width >= 640
                    text: "Guide me"
                    Accessible.name: "Draft a step-by-step guide request"
                    Accessible.description: "CtrlSpeak will show the steps. You make each change."
                    onClicked: {
                        dock.requestFocus()
                        dock.seedPrompt("Guide me through ")
                    }
                }

                Rectangle {
                    objectName: "dockPinnedAnnotationsPill"
                    visible: dock.hasPinnedAnnotations && dock.hasAnnotations && !dock.working && !dock.guiding
                    implicitHeight: 28
                    implicitWidth: dockPinnedRow.implicitWidth + 16
                    radius: 14
                    color: "#FFF4DC"
                    border.width: 1
                    border.color: "#E7BC6F"
                    Row {
                        id: dockPinnedRow
                        anchors.centerIn: parent
                        spacing: 5
                        Rectangle {
                            width: 6; height: 6; radius: 3
                            anchors.verticalCenter: parent.verticalCenter
                            color: "#B45309"
                        }
                        Text {
                            text: dock.pinnedAnnotationCount > 1 ? ("Pinned · " + dock.pinnedAnnotationCount) : "Pinned"
                            font.family: Theme.fontFamily
                            font.pixelSize: 11
                            font.weight: Font.DemiBold
                            color: "#8A4F04"
                        }
                    }
                }

                Button {
                    id: clearMarksBtn
                    objectName: "dockClearAnnotationsButton"
                    visible: dock.hasAnnotations && !dock.working && !dock.guiding
                    implicitHeight: 32
                    implicitWidth: clearMarksLabel.implicitWidth + 22
                    hoverEnabled: true
                    text: "Clear marks"
                    Accessible.name: "Clear on-screen annotations"
                    background: Rectangle {
                        radius: 16
                        color: clearMarksBtn.down ? "#CDE3FF" : clearMarksBtn.hovered ? "#DFEEFF" : "#EAF3FF"
                        border.width: 1
                        border.color: "#8EB8FA"
                    }
                    contentItem: Text {
                        id: clearMarksLabel
                        text: "Clear marks"
                        font.family: Theme.fontFamily
                        font.pixelSize: 12
                        font.weight: Font.DemiBold
                        color: "#1242A8"
                        horizontalAlignment: Text.AlignHCenter
                        verticalAlignment: Text.AlignVCenter
                    }
                    onClicked: dock.clearAnnotations()
                }

                Button {
                    id: modelPill
                    objectName: "dockModelPill"
                    enabled: !dock.working
                    implicitHeight: 32
                    implicitWidth: Math.min(dock.width < 640 ? 104 : 164, pillRow.implicitWidth + 22)
                    leftPadding: 11
                    rightPadding: 10
                    hoverEnabled: true
                    Accessible.name: "Select agent model, current " + dock.activeEngineLabel
                    background: Rectangle {
                        radius: 16
                        color: dock.pickerOpen ? "#DCE8FF" : modelPill.hovered && modelPill.enabled ? "#E9F1FF" : "#EFF4FF"
                        border.width: 1
                        border.color: dock.pickerOpen || modelPill.visualFocus ? Theme.accent : "#C7D6FA"
                        Behavior on color { enabled: !dock.reducedMotion; ColorAnimation { duration: 120 } }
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
                            Layout.minimumWidth: 0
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
                    visible: !dock.working && (!dock.info.handsFree || dock.reading)
                    hoverEnabled: true
                    text: dock.reading ? "Talk" : "Listen"
                    Accessible.name: dock.reading ? "Interrupt speech and start listening" : "Start hands-free listening"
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
                            text: listenBtn.text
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
                    visible: dock.working || (!!dock.info.handsFree && !dock.reading)
                    hoverEnabled: true
                    readonly property bool isStop: dock.runningTask || (dock.working && !dock.hearing)
                    readonly property bool canSteer: dock.runningTask && !!dock.info.canSteer
                    readonly property bool isMicPause: !canSteer && !isStop && (!!dock.info.handsFree || dock.hearing)
                    property int pressedRequest: -1
                    text: canSteer ? "Pause · Esc" : isStop ? "Stop · Esc" : dock.info.handsFree ? "Pause mic" : "Cancel"
                    Accessible.name: canSteer ? "Pause task and keep context, Escape"
                                     : isMicPause ? "Pause hands-free microphone" : text
                    ToolTip.visible: hovered && (canSteer || isMicPause)
                    ToolTip.delay: 480
                    ToolTip.text: canSteer
                                  ? "Pause and give a new instruction. Press Esc to pause anywhere."
                                  : "Pause hands-free listening. Click Listen anytime to resume."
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
                    onPressed: pressedRequest = dock.requestSerial
                    onCanceled: pressedRequest = -1
                    onClicked: {
                        dock.pause(pressedRequest < 0 ? dock.requestSerial : pressedRequest)
                        pressedRequest = -1
                    }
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

                    // v0.16.0 Ranked 5-Route Quick Switcher (when agentRoutes populated)
                    Button {
                        id: autoRouteChip
                        objectName: "dockRouteOption-auto"
                        visible: dock.agentRoutes.length > 0
                        readonly property bool selected: dock.agentRoutingMode !== "pinned"
                        implicitHeight: 28
                        implicitWidth: autoRouteChipText.implicitWidth + 20
                        hoverEnabled: true
                        text: "Auto (Ranked)"
                        background: Rectangle {
                            radius: 14
                            color: autoRouteChip.selected ? Theme.accent : autoRouteChip.hovered ? "#E0EBFF" : "#FFFFFF"
                            border.width: 1
                            border.color: autoRouteChip.selected ? Theme.accent : "#C8D7F8"
                        }
                        contentItem: Text {
                            id: autoRouteChipText
                            text: autoRouteChip.text
                            font.family: Theme.fontFamily
                            font.pixelSize: 12
                            font.weight: autoRouteChip.selected ? Font.DemiBold : Font.Medium
                            color: autoRouteChip.selected ? "white" : Theme.text
                            horizontalAlignment: Text.AlignHCenter
                            verticalAlignment: Text.AlignVCenter
                        }
                        onClicked: {
                            dock.pickerOpen = false
                            dock.selectRoute("", "auto")
                        }
                    }

                    Repeater {
                        model: dock.agentRoutes
                        Button {
                            id: routeChip
                            required property var modelData
                            readonly property bool selected: dock.agentRoutingMode === "pinned" && dock.agentRouteId === modelData.id
                            readonly property bool selectable: !!modelData.enabled && (!modelData.paid || !!modelData.paidOptIn)
                            readonly property string statusKey: String(modelData.status || "")
                            objectName: "dockRouteOption-" + modelData.id
                            enabled: selectable
                            implicitHeight: 28
                            implicitWidth: routeChipRow.implicitWidth + 18
                            hoverEnabled: true
                            background: Rectangle {
                                radius: 14
                                color: routeChip.selected ? Theme.accent
                                       : !routeChip.enabled ? "#F3F5FA"
                                       : routeChip.hovered ? "#E0EBFF" : "#FFFFFF"
                                border.width: 1
                                border.color: routeChip.selected ? Theme.accent : "#C8D7F8"
                            }
                            contentItem: RowLayout {
                                id: routeChipRow
                                spacing: 5
                                Rectangle {
                                    Layout.preferredWidth: 7
                                    Layout.preferredHeight: 7
                                    radius: 3.5
                                    color: (routeChip.statusKey === "rate_limited" || routeChip.statusKey === "cooldown") ? Theme.warning
                                           : (routeChip.statusKey === "credit_exhausted" || routeChip.statusKey === "quota_exhausted" || routeChip.statusKey === "budget_reached" || routeChip.statusKey === "auth_failed") ? Theme.error
                                           : (routeChip.statusKey === "ready" && routeChip.selectable && modelData.hasCredential !== false) ? Theme.success
                                           : "#9AA6C1"
                                }
                                Text {
                                    text: (modelData.shortLabel || modelData.label || modelData.id)
                                          + (modelData.paid && !modelData.paidOptIn ? " (Opt-in)"
                                             : !modelData.enabled ? " (Off)" : "")
                                    font.family: Theme.fontFamily
                                    font.pixelSize: 12
                                    font.weight: routeChip.selected ? Font.DemiBold : Font.Medium
                                    color: routeChip.selected ? "white" : (routeChip.enabled ? Theme.text : Theme.muted)
                                    verticalAlignment: Text.AlignVCenter
                                }
                            }
                            onClicked: {
                                dock.pickerOpen = false
                                dock.selectRoute(modelData.id, "pinned")
                            }
                        }
                    }

                    // Legacy fallback chips (when agentRoutes not supplied by minimal fixtures)
                    Repeater {
                        model: dock.agentRoutes.length === 0 ? dock.taskModels : []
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
                        visible: dock.agentRoutes.length === 0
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
                        visible: dock.agentRoutes.length === 0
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
                        text: "Configure routes in Commands → AI Providers"
                    }
                }
            }

            Rectangle {
                id: queuedPromptsCard
                objectName: "dockQueuedPromptsCard"
                visible: dock.hasQueuedPrompts
                Layout.fillWidth: true
                implicitHeight: Math.ceil(queuedPromptsRow.implicitHeight) + 12
                radius: 12
                color: "#ECFBF7"
                border.width: 1.2
                border.color: "#9DE0CE"

                RowLayout {
                    id: queuedPromptsRow
                    anchors.left: parent.left
                    anchors.right: parent.right
                    anchors.verticalCenter: parent.verticalCenter
                    anchors.leftMargin: 10
                    anchors.rightMargin: 8
                    spacing: 8

                    Rectangle {
                        implicitHeight: 19
                        implicitWidth: queuedBadgeTxt.implicitWidth + 12
                        radius: 9.5
                        color: "#CCF3E8"
                        border.width: 1
                        border.color: "#8AD6C2"
                        Text {
                            id: queuedBadgeTxt
                            anchors.centerIn: parent
                            text: "QUEUED (" + dock.queuedCount + ")"
                            font.family: Theme.fontFamily
                            font.pixelSize: 9
                            font.bold: true
                            font.letterSpacing: 0.5
                            color: "#0B6652"
                        }
                    }

                    Label {
                        objectName: "dockQueuedPromptsText"
                        Layout.fillWidth: true
                        Layout.minimumWidth: 0
                        font.family: Theme.fontFamily
                        font.pixelSize: 12
                        font.weight: Font.Medium
                        color: "#0F463B"
                        textFormat: Text.PlainText
                        elide: Text.ElideRight
                        text: dock.queuedPrompts.length > 0
                              ? ("“" + String(dock.queuedPrompts[0]) + "”")
                              : (dock.queuedCount === 1 ? "1 spoken request queued" : (dock.queuedCount + " spoken requests queued"))
                    }

                    Button {
                        id: clearQueueBtn
                        objectName: "dockClearQueueButton"
                        implicitHeight: 22
                        implicitWidth: clearQueueTxt.implicitWidth + 14
                        hoverEnabled: true
                        text: "Clear"
                        Accessible.name: "Clear queued voice requests"
                        background: Rectangle {
                            radius: 11
                            color: clearQueueBtn.hovered ? "#D2F4EA" : "#FFFFFF"
                            border.width: 1
                            border.color: "#96DBC8"
                        }
                        contentItem: Text {
                            id: clearQueueTxt
                            text: clearQueueBtn.text
                            font.family: Theme.fontFamily
                            font.pixelSize: 11
                            font.weight: Font.DemiBold
                            color: "#0D5A49"
                            horizontalAlignment: Text.AlignHCenter
                            verticalAlignment: Text.AlignVCenter
                        }
                        onClicked: dock.clearQueue()
                    }
                }
            }

            Rectangle {
                id: fallbackNoticeCard
                objectName: "dockFallbackNoticeCard"
                visible: dock.hasFallbackNotice
                Layout.fillWidth: true
                implicitHeight: Math.ceil(fallbackNoticeRow.implicitHeight) + 12
                radius: 12
                color: "#F0F5FF"
                border.width: 1.2
                border.color: "#A8C3FA"

                RowLayout {
                    id: fallbackNoticeRow
                    anchors.left: parent.left
                    anchors.right: parent.right
                    anchors.verticalCenter: parent.verticalCenter
                    anchors.leftMargin: 10
                    anchors.rightMargin: 8
                    spacing: 8

                    Rectangle {
                        implicitHeight: 19
                        implicitWidth: dockFailoverBadge.implicitWidth + 12
                        radius: 9.5
                        color: "#D8E7FF"
                        border.width: 1
                        border.color: "#A8C3FA"
                        Text {
                            id: dockFailoverBadge
                            anchors.centerIn: parent
                            text: "FAILOVER"
                            font.family: Theme.fontFamily
                            font.pixelSize: 9
                            font.bold: true
                            font.letterSpacing: 0.5
                            color: "#1646B0"
                        }
                    }

                    Label {
                        objectName: "dockFallbackNoticeText"
                        Layout.fillWidth: true
                        Layout.minimumWidth: 0
                        font.family: Theme.fontFamily
                        font.pixelSize: 12
                        font.weight: Font.Medium
                        color: "#1C356E"
                        textFormat: Text.PlainText
                        wrapMode: Text.Wrap
                        maximumLineCount: 2
                        elide: Text.ElideRight
                        text: dock.fallbackNotice
                    }

                    Button {
                        id: dismissFallbackBtn
                        objectName: "dockDismissFallbackButton"
                        implicitWidth: 22
                        implicitHeight: 22
                        hoverEnabled: true
                        text: "×"
                        Accessible.name: "Dismiss fallback notice"
                        background: Rectangle {
                            radius: 11
                            color: dismissFallbackBtn.hovered ? "#DCE8FF" : "#FFFFFF"
                            border.width: 1
                            border.color: "#B8CEFA"
                        }
                        contentItem: Text {
                            text: "×"
                            font.family: Theme.fontFamily
                            font.pixelSize: 13
                            color: Theme.muted
                            horizontalAlignment: Text.AlignHCenter
                            verticalAlignment: Text.AlignVCenter
                        }
                        onClicked: dock.dismissFallbackNotice()
                    }
                }
            }

            Rectangle {
                id: visionNoticeCard
                objectName: "dockVisionNoticeCard"
                visible: dock.hasVisionNotice
                Layout.fillWidth: true
                implicitHeight: Math.ceil(visionNoticeRow.implicitHeight) + 12
                radius: 12
                color: "#F2F1FF"
                border.width: 1.2
                border.color: "#C4BFF6"

                RowLayout {
                    id: visionNoticeRow
                    anchors.left: parent.left
                    anchors.right: parent.right
                    anchors.verticalCenter: parent.verticalCenter
                    anchors.leftMargin: 10
                    anchors.rightMargin: 8
                    spacing: 8

                    Rectangle {
                        implicitHeight: 19
                        implicitWidth: dockVisionBadge.implicitWidth + 12
                        radius: 9.5
                        color: "#E6E2FF"
                        border.width: 1
                        border.color: "#C4BFF6"
                        Text {
                            id: dockVisionBadge
                            anchors.centerIn: parent
                            text: "VISION"
                            font.family: Theme.fontFamily
                            font.pixelSize: 9
                            font.bold: true
                            font.letterSpacing: 0.5
                            color: "#4E3FA8"
                        }
                    }

                    Label {
                        objectName: "dockVisionNoticeText"
                        Layout.fillWidth: true
                        Layout.minimumWidth: 0
                        font.family: Theme.fontFamily
                        font.pixelSize: 12
                        font.weight: Font.Medium
                        color: "#2B2A5A"
                        textFormat: Text.PlainText
                        wrapMode: Text.Wrap
                        maximumLineCount: 2
                        elide: Text.ElideRight
                        text: dock.visionNotice
                    }

                    Button {
                        id: dismissVisionBtn
                        objectName: "dockDismissVisionButton"
                        implicitWidth: 22
                        implicitHeight: 22
                        hoverEnabled: true
                        text: "×"
                        Accessible.name: "Dismiss vision capability hint"
                        background: Rectangle {
                            radius: 11
                            color: dismissVisionBtn.hovered ? "#E6E2FF" : "#FFFFFF"
                            border.width: 1
                            border.color: "#C4BFF6"
                        }
                        contentItem: Text {
                            text: "×"
                            font.family: Theme.fontFamily
                            font.pixelSize: 13
                            color: Theme.muted
                            horizontalAlignment: Text.AlignHCenter
                            verticalAlignment: Text.AlignVCenter
                        }
                        onClicked: {
                            dock.dismissedVisionNotice = dock.visionNotice
                            dock.dismissVisionNotice()
                        }
                    }
                }
            }

            Rectangle {
                id: elevatedNoticeCard
                objectName: "dockElevatedNoticeCard"
                visible: dock.hasElevatedNotice
                Layout.fillWidth: true
                implicitHeight: Math.ceil(elevatedNoticeRow.implicitHeight) + 14
                radius: 13
                color: "#FFF6E5"
                border.width: 1.2
                border.color: "#E8BA6B"

                RowLayout {
                    id: elevatedNoticeRow
                    anchors.left: parent.left
                    anchors.right: parent.right
                    anchors.verticalCenter: parent.verticalCenter
                    anchors.leftMargin: 10
                    anchors.rightMargin: 11
                    spacing: 8

                    Rectangle {
                        implicitHeight: 20
                        implicitWidth: adminBadgeText.implicitWidth + 14
                        radius: 10
                        color: "#FBE0AE"
                        border.width: 1
                        border.color: "#E7B966"
                        Text {
                            id: adminBadgeText
                            anchors.centerIn: parent
                            text: "ADMIN"
                            font.family: Theme.fontFamily
                            font.pixelSize: 10
                            font.bold: true
                            font.letterSpacing: 0.6
                            color: "#8A4F04"
                        }
                    }

                    Label {
                        objectName: "dockElevatedNoticeText"
                        Layout.fillWidth: true
                        font.family: Theme.fontFamily
                        font.pixelSize: 12
                        font.weight: Font.Medium
                        color: "#6B3C04"
                        textFormat: Text.PlainText
                        wrapMode: Text.Wrap
                        maximumLineCount: 2
                        elide: Text.ElideRight
                        text: dock.elevatedNotice
                    }
                }
            }

            Rectangle {
                id: resultRow
                objectName: "dockResultRow"
                visible: dock.hasResultBanner && dock.replyPrimary.length > 0
                Layout.fillWidth: true
                implicitHeight: replyCardLayout.implicitHeight + 16
                radius: 14
                color: dock.browsing ? "#EEF0FF"
                       : dock.guiding ? (dock.guideComplete ? "#E5F9F4" : "#F0F1FF")
                       : dock.pausedTask ? "#FFF8EB"
                       : dock.awaitingReply ? "#ECF4FF"
                       : dock.replyKind === "reply" ? "#F0F6FF"
                       : dock.resultIsSuccess ? "#EBF8F4"
                       : dock.resultIsAlert ? "#FFF2F4"
                       : "#F2F6FF"
                border.width: 1
                border.color: dock.browsing ? "#BBC4F4"
                              : dock.pausedTask ? "#E9CA96"
                              : dock.guiding ? "#B9C3FA"
                              : dock.awaitingReply ? "#9EBFFA"
                              : dock.replyKind === "reply" ? "#C0D5FA"
                              : dock.resultIsSuccess ? "#BCE6D8"
                              : dock.resultIsAlert ? "#F3C3CE"
                              : "#D3DFF9"

                ColumnLayout {
                    id: replyCardLayout
                    anchors.fill: parent
                    anchors.leftMargin: 11
                    anchors.rightMargin: 10
                    anchors.topMargin: 8
                    anchors.bottomMargin: 8
                    spacing: 5

                    RowLayout {
                        Layout.fillWidth: true
                        spacing: 8

                        Rectangle {
                            Layout.preferredWidth: 19
                            Layout.preferredHeight: 19
                            Layout.alignment: Qt.AlignTop
                            Layout.topMargin: 1
                            radius: 9.5
                            color: dock.pausedTask ? "#FBE3B7"
                                   : dock.awaitingReply ? "#D3E4FF"
                                   : dock.replyKind === "reply" ? "#D8E7FF"
                                   : dock.resultIsSuccess ? "#CBEFE3"
                                   : dock.resultIsAlert ? "#FDD8E0"
                                   : "#DCE7FF"
                            Text {
                                anchors.centerIn: parent
                                text: dock.browsing ? "↶"
                                      : dock.guiding ? (dock.guideComplete ? "✓" : String(dock.guideStep || "i"))
                                      : dock.pausedTask ? "‖"
                                      : dock.awaitingReply ? "?"
                                      : dock.replyKind === "reply" ? "✦"
                                      : dock.resultIsSuccess ? "✓"
                                      : dock.resultIsAlert ? "!"
                                      : "·"
                                font.family: Theme.fontFamily
                                font.pixelSize: 11
                                font.bold: true
                                color: dock.pausedTask ? Theme.warning
                                       : dock.awaitingReply || dock.replyKind === "reply" ? Theme.accent
                                       : dock.resultIsSuccess ? Theme.success
                                       : dock.resultIsAlert ? Theme.error
                                       : Theme.accent
                            }
                        }

                        ColumnLayout {
                            Layout.fillWidth: true
                            spacing: 4

                            RowLayout {
                                visible: dock.cardBadgeLabel.length > 0
                                Layout.fillWidth: true
                                spacing: 6

                                Rectangle {
                                    implicitHeight: 18
                                    implicitWidth: cardBadgeText.implicitWidth + 12
                                    radius: 9
                                    color: dock.pausedTask ? "#F8DFB0"
                                           : dock.awaitingReply ? "#D3E4FF"
                                           : "#DBE8FF"
                                    Text {
                                        id: cardBadgeText
                                        anchors.centerIn: parent
                                        text: dock.cardBadgeLabel
                                        font.family: Theme.fontFamily
                                        font.pixelSize: 10
                                        font.bold: true
                                        font.letterSpacing: 0.6
                                        color: dock.pausedTask ? Theme.warning : Theme.accent
                                    }
                                }

                                Label {
                                    objectName: "dockReplyMeta"
                                    visible: dock.replySecondary.length > 0
                                    Layout.fillWidth: true
                                    font.family: Theme.fontFamily
                                    font.pixelSize: 11
                                    color: Theme.muted
                                    textFormat: Text.PlainText
                                    elide: Text.ElideRight
                                    text: dock.replySecondary
                                }
                            }

                            Label {
                                objectName: "dockGuideNotice"
                                visible: dock.guiding && !!dock.guideNotice
                                Layout.fillWidth: true; Layout.minimumWidth: 0
                                textFormat: Text.PlainText
                                wrapMode: Text.Wrap; maximumLineCount: 2; elide: Text.ElideRight
                                font.pixelSize: 12; color: dock.info.guideTouched ? Theme.success : Theme.warning
                                text: dock.guideNotice
                            }

                            Label {
                                objectName: "dockSpeechError"
                                visible: !!dock.info.speechNotice
                                Layout.fillWidth: true
                                text: dock.info.speechNotice || ""
                                textFormat: Text.PlainText
                                wrapMode: Text.Wrap
                                color: Theme.warning; font.pixelSize: 12
                            }
                            Flickable {
                                id: replyScroll
                                objectName: "dockReplyScroll"
                                Layout.fillWidth: true
                                implicitHeight: Math.min(dock.guiding ? 85 : 132, Math.max(20, Math.ceil(replyText.implicitHeight)))
                                contentWidth: width
                                contentHeight: replyText.implicitHeight
                                clip: true
                                boundsBehavior: Flickable.StopAtBounds
                                interactive: contentHeight > height
                                ScrollBar.vertical: ScrollBar {
                                    policy: replyScroll.contentHeight > replyScroll.height ? ScrollBar.AlwaysOn : ScrollBar.AlwaysOff
                                }

                                Label {
                                    id: replyText
                                    objectName: "dockReplyText"
                                    width: Math.max(40, replyScroll.width - 10)
                                    font.family: Theme.fontFamily
                                    font.pixelSize: 13
                                    font.weight: Font.Medium
                                    color: Theme.text
                                    textFormat: Text.PlainText
                                    wrapMode: Text.Wrap
                                    text: dock.replyPrimary
                                    NumberAnimation {
                                        id: turnTransition
                                        target: replyText
                                        property: "opacity"
                                        from: 0.58
                                        to: 1
                                        duration: 130
                                        easing.type: Easing.OutCubic
                                    }
                                }
                            }

                            Label {
                                objectName: "dockReplySubMeta"
                                visible: dock.cardBadgeLabel.length === 0 && dock.replySecondary.length > 0
                                Layout.fillWidth: true
                                font.family: Theme.fontFamily
                                font.pixelSize: 12
                                color: Theme.muted
                                textFormat: Text.PlainText
                                elide: Text.ElideRight
                                text: dock.replySecondary
                            }
                        }

                        RowLayout {
                            Layout.alignment: Qt.AlignTop
                            spacing: 4

                            Button {
                                id: readReplyBtn
                                objectName: "dockReadReplyButton"
                                visible: !dock.browsing && !dock.working && !dock.hasNumbers && (dock.awaitingReply || dock.replyKind === "reply" || (dock.guiding && dock.guideStep > 0))
                                implicitHeight: 26
                                implicitWidth: readRow.implicitWidth + 20
                                hoverEnabled: true
                                text: dock.reading ? "Stop" : "Read"
                                Accessible.name: dock.reading ? "Stop reading aloud" : "Read reply aloud with Windows"
                                background: Rectangle {
                                    radius: 13
                                    color: dock.reading ? "#D4E5FF" : readReplyBtn.hovered ? "#EEF4FF" : "white"
                                    border.color: readReplyBtn.visualFocus ? Theme.accent : "#B8CCF8"
                                    Behavior on color { enabled: !dock.reducedMotion; ColorAnimation { duration: 120 } }
                                }
                                contentItem: Item {
                                    Row {
                                        id: readRow
                                        anchors.centerIn: parent
                                        spacing: 4
                                        Image {
                                            source: "../../assets/aurora/agent-speaker.svg"
                                            sourceSize: Qt.size(32,32)
                                            width: 15; height: 15
                                            anchors.verticalCenter: parent.verticalCenter
                                            Accessible.ignored: true
                                        }
                                        Text {
                                            text: readReplyBtn.text
                                            anchors.verticalCenter: parent.verticalCenter
                                            font.family: Theme.fontFamily; font.pixelSize: 11
                                            font.weight: Font.DemiBold; color: "#1946A9"
                                        }
                                    }
                                }
                                onClicked: dock.readReply()
                            }

                            Button {
                                id: copyReplyBtn
                                objectName: "dockCopyReplyButton"
                                visible: !dock.hasNumbers && dock.replyPrimary.length > 0
                                implicitHeight: 24
                                implicitWidth: copyBtnText.implicitWidth + 16
                                hoverEnabled: true
                                text: dock.copiedFeedback ? "Copied ✓" : "Copy"
                                Accessible.name: dock.browsing ? "Copy this earlier response" : "Copy reply text"
                                background: Rectangle {
                                    radius: 12
                                    color: dock.copiedFeedback ? "#D1F3E8"
                                           : copyReplyBtn.down ? "#DCE7FF"
                                           : copyReplyBtn.hovered ? "#EEF4FF" : "#FFFFFF"
                                    border.width: 1
                                    border.color: dock.copiedFeedback ? "#9ADAC4" : "#C7D7FA"
                                }
                                contentItem: Text {
                                    id: copyBtnText
                                    text: copyReplyBtn.text
                                    font.family: Theme.fontFamily
                                    font.pixelSize: 11
                                    font.weight: Font.DemiBold
                                    color: dock.copiedFeedback ? Theme.success : Theme.text
                                    horizontalAlignment: Text.AlignHCenter
                                    verticalAlignment: Text.AlignVCenter
                                }
                                onClicked: {
                                    dock.copyReply(dock.replyPrimary)
                                    dock.copiedFeedback = true
                                    copiedTimer.restart()
                                }
                            }

                            Button {
                                id: dismissCardBtn
                                objectName: "dockDismissCardButton"
                                visible: dock.hasResultBanner && !dock.guiding
                                implicitWidth: 24
                                implicitHeight: 24
                                hoverEnabled: true
                                text: "×"
                                Accessible.name: "Dismiss reply and clear conversation"
                                background: Rectangle {
                                    radius: 12
                                    color: dismissCardBtn.hovered ? "#E8EFFD" : "#FFFFFF"
                                    border.width: 1
                                    border.color: "#CEDAF8"
                                }
                                contentItem: Text {
                                    text: "×"
                                    font.family: Theme.fontFamily
                                    font.pixelSize: 14
                                    color: Theme.muted
                                    horizontalAlignment: Text.AlignHCenter
                                    verticalAlignment: Text.AlignVCenter
                                }
                                onClicked: dock.clearConversation()
                            }
                        }
                    }
                    RowLayout {
                        objectName: "dockQuickActionsRow"
                        Layout.fillWidth: true
                        Layout.topMargin: 2
                        visible: dock.canRetryResult || dock.canFollowUpResult
                        spacing: 7

                        Item { Layout.fillWidth: true; Layout.minimumWidth: 0 }

                        GuideButton {
                            id: dockRetryBtn
                            objectName: "dockRetryButton"
                            visible: dock.canRetryResult
                            text: "Retry"
                            Accessible.name: "Retry the last prompt"
                            onClicked: {
                                dock.pickerOpen = false
                                dock.submitPrompt(dock.lastPrompt)
                            }
                        }

                        GuideButton {
                            id: dockFollowUpBtn
                            objectName: "dockFollowUpButton"
                            visible: dock.canFollowUpResult
                            text: "Follow up"
                            primary: dock.awaitingReply || dock.pausedTask
                            Accessible.name: "Focus input to ask a follow-up"
                            onClicked: {
                                dock.requestFocus()
                                dock.focusInput()
                            }
                        }
                    }
                    RowLayout {
                        objectName: "dockReplyNavigation"
                        Layout.fillWidth: true
                        visible: dock.canBrowse
                        spacing: 7
                        GuideButton {
                            objectName: "dockEarlierReply"
                            text: "Earlier"
                            enabled: dock.replyOffset < dock.earlierReplies.length
                            Accessible.name: "Show the previous response. Alt plus Up"
                            onClicked: dock.browseReply(dock.replyOffset + 1)
                        }
                        Label {
                            objectName: "dockReplyPosition"
                            Layout.fillWidth: true
                            horizontalAlignment: Text.AlignHCenter
                            color: "#3D5186"; font.pixelSize: 12; font.weight: Font.DemiBold
                            text: (dock.browsing ? "Response " : "Latest · ")
                                  + (dock.earlierReplies.length + 1 - dock.replyOffset)
                                  + " of " + (dock.earlierReplies.length + 1)
                        }
                        GuideButton {
                            objectName: "dockNewerReply"
                            visible: dock.replyOffset > 1
                            text: "Newer"
                            Accessible.name: "Show the next response. Alt plus Down"
                            onClicked: dock.browseReply(dock.replyOffset - 1)
                        }
                        GuideButton {
                            objectName: "dockLatestReply"
                            text: "Latest"
                            enabled: dock.browsing
                            primary: dock.browsing
                            Accessible.name: "Return to the latest response"
                            onClicked: dock.browseReply(0)
                        }
                    }
                    RowLayout {
                        objectName: "dockGuideActions"
                        Layout.fillWidth: true
                        Layout.topMargin: 3
                        visible: dock.guiding && !dock.working
                        spacing: 7

                        GuideButton {
                            objectName: "dockGuideEndButton"
                            text: "End guide"
                            onClicked: dock.guideAction("end")
                        }
                        Item { Layout.fillWidth: true; Layout.minimumWidth: 0 }
                        GuideButton {
                            objectName: "dockGuideBackButton"
                            text: "Back"
                            enabled: dock.guideStep > 1
                            Accessible.name: "Review the previous instruction without sharing the screen"
                            onClicked: dock.guideAction("back")
                        }
                        GuideButton {
                            objectName: "dockGuideCheckButton"
                            text: "Check screen"
                            Accessible.name: "Refresh the hint using the current screen"
                            primary: dock.guideStep === 0 || dock.guideComplete
                            onClicked: dock.guideAction("check")
                        }
                        GuideButton {
                            objectName: "dockGuideNextButton"
                            text: dock.guideReview ? "Forward" : "Next step"
                            visible: dock.guideStep > 0 && !dock.guideComplete
                            enabled: dock.guideReview || !dock.info.guideAtLimit
                            primary: true
                            Accessible.name: dock.guideReview ? "Review the next instruction"
                                    : "Check the current screen and show the next step"
                            onClicked: dock.guideAction("next")
                        }
                    }
                }
            }
        }
    }
}
