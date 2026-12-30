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
    readonly property bool hasReport: !!last.version
    readonly property bool busy: !!info.busy
    readonly property bool compact: width < 740
    readonly property string outcome: ({
        done: "Completion reported", reply: "Answered", question: "Asked a question",
        paused: "Paused", cancelled: "Cancelled", guide: "Guided", stopped: "Stopped", unverified: "Result unverified"
    })[last.result] || "Finished"
    readonly property string mode: ({ask: "Ask only", guide: "Guide", run: "Task"})[last.mode] || "Task"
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
    spacing: 14
    function elapsed(ms) {
        return ms >= 1000 ? (ms/1000).toFixed(2) + " s" : Math.round(ms) + " ms"
    }
    function count(n, single, plural) {
        return (n || 0) + " " + (n === 1 ? single : plural)
    }
    onBusyChanged: feedback = ""
    Timer { id: dismiss; interval: 4000; onTriggered: timeline.feedback = "" }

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
                        anchors.centerIn: parent; width: 24; height: 24; sourceSize: Qt.size(48,48)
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
                        x: Math.floor(parent.width * timeline.portions.slice(0, index).reduce((n,p) => n + p.value, 0) /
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
                Layout.fillWidth: true; spacing: 14
                Label {
                    objectName: "taskTimingMessage"
                    Layout.fillWidth: true; Layout.minimumWidth: 0
                    wrapMode: Text.Wrap; color: Theme.muted; font.pixelSize: 12
                    text: timeline.feedback || "The report contains timings, counts and step types. It omits text, app names, audio and screenshots."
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
                    enabled: !timeline.busy && (timeline.hasReport || !!(timeline.info.history || []).length)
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
