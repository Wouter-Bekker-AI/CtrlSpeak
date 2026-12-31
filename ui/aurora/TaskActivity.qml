import QtQuick
import QtQuick.Controls
import QtQuick.Layouts
import "components"

ColumnLayout {
    id: timeline
    objectName: "agentActivity"
    required property var backend
    required property var info
    readonly property var last: info.lastRun || ({})
    readonly property var recentRuns: (info.recentRuns && info.recentRuns.length) ? info.recentRuns : []
    readonly property bool hasReport: !!last.version
    readonly property bool busy: !!info.busy
    readonly property bool compact: width < 740
    readonly property string outcome: ({
        done: "Completion reported", reply: "Answered", question: "Asked a question",
        paused: "Paused", cancelled: "Cancelled", guide: "Guided", stopped: "Stopped", unverified: "Result unverified"
    })[last.result] || "Finished"
    readonly property string mode: ({ask: "Ask only", guide: "Guide", run: "Task", task: "Task"})[last.mode] || "Task"
    readonly property string engine: ({
        openai_sub: "OpenAI Sub (Codex)",
        antigravity_sub: "Antigravity Sub",
        gemini_free: "Gemini Free",
        gemini_paid: "Gemini Paid",
        openai_paid: "OpenAI Paid",
        openai: "OpenAI",
        helium: "Helium",
        gemini: "Gemini"
    })[last.engine] || (last.engine ? String(last.engine) : "Assistant")
    readonly property real total: Number(last.totalMs || 0)
    readonly property real plan: Number(last.planMs || 0)
    readonly property real observe: Number(last.observeMs || 0)
    readonly property real review: Number(last.reviewMs || 0)
    readonly property var portions: [
        {title: "Screen checks", value: observe, ink: "#146ACE"},
        {title: "Planner", value: plan, ink: "#6748CD"},
        {title: "Review", value: review, ink: "#BC661A"},
        {title: "Other", value: Math.max(0, total - plan - observe - review), ink: "#078576"}
    ]
    property string feedback: ""
    property bool diagCopied: false
    spacing: 14

    function elapsed(ms) {
        var n = Number(ms || 0)
        return n >= 1000 ? (n / 1000).toFixed(n >= 10000 ? 1 : 2) + " s" : Math.round(n) + " ms"
    }

    function count(n, single, plural) {
        return (n || 0) + " " + (n === 1 ? single : plural)
    }

    function shortTime(iso) {
        var raw = String(iso || "").trim()
        var m = raw.match(/(\d{2}:\d{2}:\d{2})/)
        return m ? m[1] : (raw ? raw.slice(0, 8) : "—")
    }

    function routeDisplay(run) {
        if (!run) return "Assistant"
        var map = {
            openai_sub: "Codex",
            antigravity_sub: "Antigravity",
            gemini_free: "Gemini Free",
            gemini_paid: "Gemini Paid",
            openai_paid: "OpenAI Paid",
            openai: "OpenAI",
            helium: "Helium",
            gemini: "Gemini"
        }
        var label = String(run.routeLabel || "").trim()
        if (!label) {
            var rid = String(run.routeId || run.engine || "").trim()
            label = map[rid] || (rid || "Assistant")
        }
        var model = String(run.model || "").trim()
        return model && label.toLowerCase().indexOf(model.toLowerCase()) < 0
               ? (label + " · " + model) : label
    }

    function modeStyle(modeName) {
        var key = String(modeName || "task").toLowerCase()
        if (key === "ask") return { label: "Ask", bg: "#EEE8FF", border: "#C7B5FA", fg: "#4B2DA8" }
        if (key === "guide") return { label: "Guide", bg: "#D6F5EA", border: "#A6DFC9", fg: "#0C654C" }
        return { label: "Task", bg: "#DCEEFF", border: "#B2D2FA", fg: "#0D4E9E" }
    }

    function costStyle(run) {
        var tier = String((run && run.costTier) || "").toLowerCase()
        var usd = Number((run && run.estimatedCostUsd) || 0)
        if (tier === "paid" || (!tier && usd > 0)) {
            var formatted = usd > 0 && usd < 0.05 ? ("$" + usd.toFixed(3)) : ("$" + usd.toFixed(2))
            return { label: formatted, bg: "#FCEAD0", border: "#E9C489", fg: "#8A4F04" }
        }
        if (tier === "free") {
            return { label: "Free", bg: "#D8F5EA", border: "#A5DFC9", fg: "#0C654C" }
        }
        return { label: "Sub", bg: "#E6EEFF", border: "#C0D3FA", fg: "#1D4EA6" }
    }

    function outcomeStyle(result) {
        var key = String(result || "").toLowerCase()
        var labels = {
            done: "Done",
            completed: "Done",
            reply: "Answered",
            answered: "Answered",
            guide: "Guided",
            guided: "Guided",
            question: "Question",
            paused: "Paused",
            cancelled: "Cancelled",
            unverified: "Unverified",
            stopped: "Stopped",
            failed: "Failed",
            error: "Failed"
        }
        var label = labels[key] || (key ? (key.charAt(0).toUpperCase() + key.slice(1)) : "Finished")
        if (key === "done" || key === "completed" || key === "reply" || key === "answered" || key === "guide" || key === "guided") {
            return { label: label, bg: "#D2F4E8", border: "#9ADAC4", fg: "#0B664F" }
        }
        if (key === "stopped" || key === "failed" || key === "error") {
            return { label: label, bg: "#FFE5EA", border: "#F0A5B4", fg: "#A91E37" }
        }
        return { label: label, bg: "#FFF1D4", border: "#E8BC6E", fg: "#8A4F04" }
    }

    onBusyChanged: {
        feedback = ""
        diagCopied = false
    }
    Timer { id: dismiss; interval: 4000; onTriggered: timeline.feedback = "" }
    Timer { id: diagReset; interval: 2200; onTriggered: timeline.diagCopied = false }

    GlassCard {
        Layout.fillWidth: true
        visible: timeline.hasReport
        implicitHeight: details.implicitHeight + 34
        tint: "#EFF4FF"
        ColumnLayout {
            id: details
            anchors.fill: parent; anchors.margins: 17; spacing: 12
            RowLayout {
                Layout.fillWidth: true
                spacing: 12
                Rectangle {
                    implicitWidth: 44; implicitHeight: 44; radius: 15; color: "#DCE8FF"
                    Image {
                        anchors.centerIn: parent; width: 24; height: 24; sourceSize: Qt.size(48, 48)
                        source: "../../assets/aurora/agent-activity.svg"; Accessible.ignored: true
                    }
                }
                ColumnLayout {
                    Layout.fillWidth: true
                    Layout.minimumWidth: 0
                    spacing: 2
                    Label {
                        text: "LAST DESKTOP REQUEST"
                        color: "#3A59A2"; font.pixelSize: 11; font.letterSpacing: 1; font.bold: true
                    }
                    Label {
                        objectName: "lastRunSummary"
                        text: timeline.mode + " · " + timeline.engine + " · " + timeline.outcome
                        color: Theme.text; font.pixelSize: 18; font.bold: true
                        Layout.fillWidth: true; wrapMode: Text.Wrap
                    }
                }
                Label {
                    text: timeline.elapsed(timeline.total); color: "#184CB7"
                    font.pixelSize: 25; font.bold: true
                    Accessible.name: "Elapsed time " + text
                }
            }
            Item {
                Layout.fillWidth: true; implicitHeight: 8
                Accessible.ignored: true
                Repeater {
                    model: timeline.portions
                    Rectangle {
                        required property var modelData
                        required property int index
                        height: 8; color: modelData.ink
                        x: Math.floor(parent.width * timeline.portions.slice(0, index).reduce((n, p) => n + p.value, 0) /
                                      Math.max(1, timeline.total, timeline.plan + timeline.observe + timeline.review))
                        width: Math.floor(parent.width * modelData.value /
                                          Math.max(1, timeline.total, timeline.plan + timeline.observe + timeline.review))
                        radius: 3
                    }
                }
            }
            GridLayout {
                Layout.fillWidth: true
                columns: timeline.compact ? 2 : 4
                rowSpacing: 9; columnSpacing: 12
                Repeater {
                    model: timeline.portions
                    RowLayout {
                        required property var modelData
                        Layout.fillWidth: true; Layout.preferredWidth: 1
                        spacing: 6
                        Rectangle { width: 9; height: width; radius: width / 2; color: modelData.ink }
                        Label { text: modelData.title; font.pixelSize: 12; color: "#445B82" }
                        Label { text: timeline.elapsed(modelData.value); font.pixelSize: 13; color: Theme.text; font.bold: true }
                        Item { Layout.fillWidth: true }
                    }
                }
            }
            Rectangle {
                Layout.fillWidth: true
                radius: 13; color: "#CFFFFFFF"; border.color: "#DBE6FA"
                implicitHeight: summary.implicitHeight + 22
                ColumnLayout {
                    id: summary
                    anchors.fill: parent; anchors.margins: 11; spacing: 5
                    Label {
                        Layout.fillWidth: true; wrapMode: Text.Wrap; color: Theme.text; font.pixelSize: 13; font.bold: true
                        text: {
                            var parts = [
                                timeline.count(timeline.last.turns, "planner turn", "planner turns"),
                                timeline.count(timeline.last.observations, "screen check", "screen checks"),
                                timeline.count(timeline.last.batches, "batch", "batches"),
                                timeline.count(timeline.last.replans, "replan", "replans")
                            ]
                            if (Number(timeline.last.failovers || 0) > 0) {
                                parts.push(timeline.count(timeline.last.failovers, "failover", "failovers"))
                            }
                            return parts.join("   ·   ")
                        }
                    }
                    Label {
                        objectName: "lastRunSteps"
                        Layout.fillWidth: true; wrapMode: Text.Wrap; color: "#284C86"; font.pixelSize: 13
                        textFormat: Text.PlainText
                        text: {
                            const steps = timeline.last.actions || []
                            if (!steps.length) return "No completed desktop steps."
                            const start = steps.length > 12 ? "…  →  " : ""
                            return start + steps.slice(-12).map(s => s.charAt(0).toUpperCase() + s.slice(1)).join("  →  ")
                        }
                    }
                    Label {
                        objectName: "lastRunNotices"
                        visible: !!text
                        Layout.fillWidth: true; wrapMode: Text.Wrap; color: "#80410D"; font.pixelSize: 12
                        text: {
                            var notices = []
                            if (Number(timeline.last.failovers || 0) > 0) {
                                var reason = String(timeline.last.fallbackReason || timeline.last.fallback_reason || "").trim()
                                notices.push(
                                    "Switched route automatically (" + timeline.count(timeline.last.failovers, "failover", "failovers")
                                    + (reason ? ": " + reason : "") + ")."
                                )
                            }
                            if (timeline.last.interruptedBatches) notices.push("A batch stopped before its last step.")
                            if (timeline.last.movedTargets) notices.push("A target moved. CtrlSpeak checked the screen again.")
                            if (timeline.last.evidence === "visual") notices.push("The screen changed. Check the final result in the app.")
                            return notices.join(" ")
                        }
                    }
                }
            }
            RowLayout {
                Layout.fillWidth: true; spacing: 10
                Label {
                    objectName: "taskTimingMessage"
                    Layout.fillWidth: true; Layout.minimumWidth: 0
                    wrapMode: Text.Wrap; color: Theme.muted; font.pixelSize: 12
                    text: timeline.feedback || "Reports include timings, route metrics, and step types only — never prompts, typed text, titles, audio, or screenshots."
                }
                GlassButton {
                    objectName: "copyAgentDiagnostics"
                    text: timeline.diagCopied ? "Copied" : "Copy diagnostic JSON"
                    Accessible.description: "Copy content-free routing and recent-runs diagnostic JSON to the clipboard"
                    enabled: !timeline.busy
                    onClicked: {
                        var ok = (timeline.backend && typeof timeline.backend.copyDiagnosticReport === "function")
                                 ? !!timeline.backend.copyDiagnosticReport()
                                 : false
                        timeline.diagCopied = ok
                        timeline.feedback = ok ? "Diagnostic JSON copied (content-free)." : "Copy failed. Try again."
                        dismiss.restart()
                        if (ok) diagReset.restart()
                    }
                }
                GlassButton {
                    objectName: "copyAgentTiming"
                    text: "Copy timing report"
                    Accessible.description: "Copy a content-free JSON report to the clipboard"
                    primary: true; enabled: !timeline.busy
                    onClicked: {
                        timeline.feedback = timeline.backend.copyTaskReport() ? "Timing report copied." : "Copy failed. Try again."
                        dismiss.restart()
                    }
                }
            }
        }
    }

    // Recent Runs (up to 15 content-free in-memory summaries)
    GlassCard {
        id: recentRunsCard
        objectName: "recentRunsCard"
        Layout.fillWidth: true
        tint: "#F4F7FF"
        implicitHeight: runsCol.implicitHeight + 34

        ColumnLayout {
            id: runsCol
            anchors.fill: parent
            anchors.margins: 17
            spacing: 10

            RowLayout {
                Layout.fillWidth: true
                spacing: 8

                Label {
                    text: "Recent runs"
                    color: Theme.text
                    font.pixelSize: 17
                    font.bold: true
                }

                Rectangle {
                    implicitHeight: 22
                    implicitWidth: runCountLabel.implicitWidth + 14
                    radius: 11
                    color: "#E4ECFF"
                    border.width: 1
                    border.color: "#C5D5FB"
                    Text {
                        id: runCountLabel
                        anchors.centerIn: parent
                        text: timeline.recentRuns.length + " / 15"
                        font.family: Theme.fontFamily
                        font.pixelSize: 11
                        font.weight: Font.DemiBold
                        color: "#1B4BB3"
                    }
                }

                Item { Layout.fillWidth: true }

                Label {
                    visible: !timeline.compact
                    text: "In-memory · content-free"
                    font.pixelSize: 11
                    color: Theme.muted
                }
            }

            Label {
                objectName: "recentRunsEmptyLabel"
                visible: timeline.recentRuns.length === 0
                Layout.fillWidth: true
                wrapMode: Text.Wrap
                font.pixelSize: 12
                color: Theme.muted
                text: "No runs recorded in memory yet. Up to 15 content-free run summaries (route, model, turns, duration, failovers, and cost tier) appear here after you run a task, Ask, or Guide."
            }

            ColumnLayout {
                visible: timeline.recentRuns.length > 0
                Layout.fillWidth: true
                spacing: 7

                Repeater {
                    model: timeline.recentRuns
                    delegate: Rectangle {
                        id: runRow
                        required property var modelData
                        required property int index
                        readonly property var ms: timeline.modeStyle(modelData.mode)
                        readonly property var cs: timeline.costStyle(modelData)
                        readonly property var os: timeline.outcomeStyle(modelData.outcome)
                        readonly property int failCount: Number(modelData.failovers || 0)

                        objectName: "recentRunRow-" + index
                        Layout.fillWidth: true
                        implicitHeight: runRowLayout.implicitHeight + 16
                        radius: 12
                        color: "#FAFCFF"
                        border.width: 1
                        border.color: "#DCE5F8"

                        RowLayout {
                            id: runRowLayout
                            anchors.left: parent.left
                            anchors.right: parent.right
                            anchors.verticalCenter: parent.verticalCenter
                            anchors.leftMargin: 12
                            anchors.rightMargin: 12
                            spacing: 9

                            Label {
                                text: timeline.shortTime(modelData.timestampUtc)
                                textFormat: Text.PlainText
                                font.pixelSize: 11
                                font.weight: Font.Medium
                                color: Theme.muted
                                Layout.preferredWidth: 56
                            }

                            Rectangle {
                                implicitHeight: 21
                                implicitWidth: Math.max(46, modeBadgeTxt.implicitWidth + 12)
                                radius: 10.5
                                color: runRow.ms.bg
                                border.width: 1
                                border.color: runRow.ms.border
                                Text {
                                    id: modeBadgeTxt
                                    anchors.centerIn: parent
                                    text: runRow.ms.label
                                    font.family: Theme.fontFamily
                                    font.pixelSize: 10
                                    font.bold: true
                                    color: runRow.ms.fg
                                }
                            }

                            ColumnLayout {
                                Layout.fillWidth: true
                                Layout.minimumWidth: 0
                                spacing: 2

                                RowLayout {
                                    Layout.fillWidth: true
                                    spacing: 6
                                    Label {
                                        text: timeline.routeDisplay(modelData)
                                        textFormat: Text.PlainText
                                        font.pixelSize: 12
                                        font.weight: Font.DemiBold
                                        color: Theme.text
                                        elide: Text.ElideRight
                                        Layout.fillWidth: true
                                        Layout.minimumWidth: 0
                                    }
                                    Rectangle {
                                        visible: !!modelData.visionPreferred
                                        implicitHeight: 18
                                        implicitWidth: visionTagTxt.implicitWidth + 10
                                        radius: 9
                                        color: "#ECE9FF"
                                        border.width: 1
                                        border.color: "#CBC3FA"
                                        Text {
                                            id: visionTagTxt
                                            anchors.centerIn: parent
                                            text: "VISION"
                                            font.family: Theme.fontFamily
                                            font.pixelSize: 9
                                            font.bold: true
                                            color: "#4B3AA3"
                                        }
                                    }
                                    Rectangle {
                                        objectName: "recentRunFailover-" + index
                                        visible: runRow.failCount > 0
                                        implicitHeight: 18
                                        implicitWidth: foTagTxt.implicitWidth + 10
                                        radius: 9
                                        color: "#FFF1D4"
                                        border.width: 1
                                        border.color: "#E8BC6E"
                                        Text {
                                            id: foTagTxt
                                            anchors.centerIn: parent
                                            text: runRow.failCount > 1 ? ("Failover ×" + runRow.failCount) : "Failover"
                                            font.family: Theme.fontFamily
                                            font.pixelSize: 9
                                            font.bold: true
                                            color: "#8A4F04"
                                        }
                                    }
                                }

                                Label {
                                    Layout.fillWidth: true
                                    textFormat: Text.PlainText
                                    font.pixelSize: 11
                                    color: Theme.muted
                                    elide: Text.ElideRight
                                    text: {
                                        var parts = [
                                            timeline.count(Number(modelData.turns || 0), "turn", "turns"),
                                            timeline.elapsed(modelData.wallMs || 0)
                                        ]
                                        var reason = String(modelData.fallbackReason || "").trim()
                                        if (runRow.failCount > 0 && reason) parts.push(reason)
                                        return parts.join(" · ")
                                    }
                                }
                            }

                            Rectangle {
                                implicitHeight: 21
                                implicitWidth: Math.max(40, costBadgeTxt.implicitWidth + 12)
                                radius: 10.5
                                color: runRow.cs.bg
                                border.width: 1
                                border.color: runRow.cs.border
                                Text {
                                    id: costBadgeTxt
                                    anchors.centerIn: parent
                                    text: runRow.cs.label
                                    font.family: Theme.fontFamily
                                    font.pixelSize: 10
                                    font.weight: Font.DemiBold
                                    color: runRow.cs.fg
                                }
                            }

                            Rectangle {
                                implicitHeight: 21
                                implicitWidth: Math.max(60, outcomeBadgeTxt.implicitWidth + 14)
                                radius: 10.5
                                color: runRow.os.bg
                                border.width: 1
                                border.color: runRow.os.border
                                Text {
                                    id: outcomeBadgeTxt
                                    anchors.centerIn: parent
                                    text: runRow.os.label
                                    font.family: Theme.fontFamily
                                    font.pixelSize: 10
                                    font.weight: Font.DemiBold
                                    color: runRow.os.fg
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    GlassCard {
        Layout.fillWidth: true
        implicitHeight: activity.implicitHeight + 36
        ColumnLayout {
            id: activity; anchors.fill: parent; anchors.margins: 18; spacing: 10
            RowLayout {
                Layout.fillWidth: true
                Label { text: "Recent requests"; color: Theme.text; font.pixelSize: 17; font.bold: true; Layout.fillWidth: true }
                GlassButton {
                    objectName: "clearAgentActivity"
                    text: "Clear activity"
                    enabled: !timeline.busy && (timeline.hasReport || !!(timeline.info.history || []).length || timeline.recentRuns.length > 0)
                    onClicked: timeline.backend.clearCommandActivity()
                }
            }
            Label {
                Layout.fillWidth: true; wrapMode: Text.Wrap; color: Theme.muted
                text: timeline.busy ? (timeline.info.title || "") + "  ·  " + (timeline.info.message || "") :
                      (timeline.info.history || []).length ? "Up to eight requests stay in memory until you clear them or turn off Commands."
                      : "Your recent requests will appear here. Run a desktop task to see its timing report."
                textFormat: Text.PlainText
            }
            Repeater {
                model: timeline.info.history || []
                RowLayout {
                    required property var modelData
                    Layout.fillWidth: true; spacing: 12
                    Label {
                        text: modelData.action || ""; textFormat: Text.PlainText
                        font.bold: true; color: Theme.text; Layout.preferredWidth: 108; wrapMode: Text.Wrap
                    }
                    Label {
                        text: [modelData.app, modelData.route].filter(v => !!v).join(" · ")
                        textFormat: Text.PlainText; color: Theme.muted
                        Layout.preferredWidth: timeline.compact ? 126 : 188; wrapMode: Text.Wrap
                    }
                    Label {
                        text: modelData.result || ""; textFormat: Text.PlainText
                        color: Theme.text; Layout.fillWidth: true; Layout.minimumWidth: 0; wrapMode: Text.Wrap
                    }
                    Label { text: timeline.elapsed(modelData.elapsed || 0); color: Theme.muted }
                }
            }
        }
    }
}
