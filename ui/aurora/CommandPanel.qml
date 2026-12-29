import QtQuick
import QtQuick.Controls
import QtQuick.Layouts
import "components"

Rectangle {
    id: panel
    property var info: ({})
    readonly property bool checking: info.phase === "verify"
    readonly property bool reviewing: info.phase === "review" || checking
    readonly property bool singleAction: reviewing && !checking && !!info.runningTask
    readonly property int leftSeconds: Math.max(0, Number(info.seconds) || 0)
    signal approve(int number)
    signal dismiss()
    signal choose(int number, int index)
    gradient: Gradient {
        GradientStop { position: 0; color: panel.singleAction ? "#E7EFFF" : "#F2F6FF" }
        GradientStop { position: .65; color: "#FCFDFF" }
        GradientStop { position: 1; color: "#F3F6FF" }
    }
    border.width: 1; border.color: "#87A8ED"; radius: 20
    Accessible.role: Accessible.Dialog
    Accessible.name: info.title || "CtrlSpeak"
    Accessible.description: info.message || ""
    ColumnLayout {
        anchors.fill: parent; anchors.margins: 17; spacing: 6
        RowLayout {
            Layout.fillWidth: true
            spacing: 8
            Image {
                source: panel.singleAction ? "../../assets/aurora/agent-lock.svg" : "../../assets/aurora/commands.svg"
                Layout.preferredHeight: 20; Layout.preferredWidth: 20
                sourceSize.width: 32; sourceSize.height: 32
                Accessible.ignored: true
            }
            Label {
                text: panel.singleAction ? "ACTION REVIEW" : "CTRLSPEAK  /  COMMANDS"
                color: "#214DAD"; font.pixelSize: 11; font.bold: true; font.letterSpacing: 1.2
            }
            Item { Layout.fillWidth: true }
            Rectangle {
                readonly property bool urgent: panel.reviewing && panel.leftSeconds <= 5
                implicitWidth: Math.max(54, clock.implicitWidth + 16); implicitHeight: panel.singleAction ? 26 : 20
                radius: height/2; color: urgent ? "#FFE6D9" : "#D8E6FF"
                Label {
                    id: clock; anchors.centerIn: parent
                    text: panel.reviewing ? panel.leftSeconds + " s" : "ESC"
                    color: parent.urgent ? "#8F3008" : "#204B99"; font.pixelSize: 12; font.bold: true
                }
            }
        }
        Rectangle {
            Layout.fillWidth: true; implicitHeight: 3; visible: panel.singleAction
            color: "#DAE4F9"; radius: 2
            Rectangle {
                height: parent.height; radius: parent.radius
                width: Math.min(1, panel.leftSeconds / 30) * parent.width
                color: panel.leftSeconds <= 5 ? "#BB5119" : "#3975F6"
                Behavior on width {
                    enabled: panel.singleAction && !panel.info.reducedMotion && !Theme.reducedMotion
                    NumberAnimation { duration: 175; easing.type: Easing.OutCubic }
                }
            }
        }
        Label {
            text: panel.singleAction ? "Allow this action?" : panel.info.title || ""
            textFormat: Text.PlainText; color: Theme.text; font.pixelSize: panel.singleAction ? 21 : 19
            font.bold: true; Layout.fillWidth: true; elide: Text.ElideRight
        }
        Label {
            objectName: "reviewAction"
            text: panel.info.message || ""; textFormat: Text.PlainText
            color: panel.singleAction ? "#213D71" : Theme.muted; wrapMode: Text.Wrap
            Layout.fillWidth: true; font.pixelSize: panel.singleAction ? 15 : 13
            font.weight: panel.singleAction ? Font.Medium : Font.Normal
        }
        Label {
            visible: panel.singleAction
            text: "This step only. Esc cancels the task."
            color: Theme.muted; font.pixelSize: 13; Layout.fillWidth: true
        }
        Label {
            visible: panel.reviewing && (panel.info.steps || []).length > 1
            text: (panel.info.steps || []).map((v,i) => (i+1) + ". " + v).join("   →   ")
            textFormat: Text.PlainText; wrapMode: Text.Wrap; font.pixelSize: 13
            color: Theme.accent; Layout.fillWidth: true
        }
        Repeater {
            model: panel.info.choices || []
            GlassButton {
                required property int index
                required property string modelData
                property int ticket: -1
                Layout.fillWidth: true
                text: (panel.info.choices.length === 1 ? "Click   " : (index + 1) + "    ") + modelData
                onPressed: ticket = panel.info.number
                onClicked: panel.choose(ticket, index)
            }
        }
        RowLayout {
            Layout.fillWidth: true
            visible: panel.reviewing
            spacing: 10
            GlassButton {
                objectName: "cancelStepButton"
                Layout.fillWidth: true; text: "Cancel"; onClicked: panel.dismiss()
            }
            GlassButton {
                id: run; property int ticket: -1
                objectName: "approveStepButton"
                enabled: !panel.singleAction || panel.leftSeconds > 0
                Accessible.description: panel.info.message || ""
                Layout.fillWidth: true; primary: true; text: panel.checking ?
                    (panel.info.index === (panel.info.steps || []).length - 1 ? "I checked · Finish" : "I checked · Continue")
                    : panel.singleAction ? "Allow once" : (panel.info.steps || []).length > 1 ? "Run this step" : "Run once"
                onPressed: ticket = panel.info.number
                onClicked: panel.approve(ticket)
            }
        }
    }
}
