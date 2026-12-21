import QtQuick
import QtQuick.Controls
import QtQuick.Layouts
import "components"

Rectangle {
    id: panel
    property var info: ({})
    readonly property bool checking: info.phase === "verify"
    readonly property bool reviewing: info.phase === "review" || checking
    signal approve(int number)
    signal dismiss()
    signal choose(int number, int index)
    color: "#FAFCFF"
    border.width: 2; border.color: "#9AB8FA"; radius: 19
    ColumnLayout {
        anchors.fill: parent; anchors.margins: 17; spacing: 6
        RowLayout {
            Layout.fillWidth: true
            Image { source: "../../assets/aurora/commands.svg"; Layout.preferredHeight: 19; Layout.preferredWidth: 19 }
            Label { text: "CTRLSPEAK  /  COMMANDS"; color: Theme.accent; font.pixelSize: 11; font.bold: true; font.letterSpacing: 1 }
            Item { Layout.fillWidth: true }
            Label { text: panel.reviewing ? panel.info.seconds + " s" : "ESC"; color: Theme.muted; font.pixelSize: 11 }
        }
        Label { text: panel.info.title || ""; textFormat: Text.PlainText; color: Theme.text; font.pixelSize: 19; font.bold: true; Layout.fillWidth: true; elide: Text.ElideRight }
        Label { text: panel.info.message || ""; textFormat: Text.PlainText; color: Theme.muted; wrapMode: Text.Wrap; Layout.fillWidth: true; font.pixelSize: 13 }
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
            GlassButton { Layout.fillWidth: true; text: "Cancel"; onClicked: panel.dismiss() }
            GlassButton {
                id: run; property int ticket: -1
                Layout.fillWidth: true; primary: true; text: panel.checking ?
                    (panel.info.index === (panel.info.steps || []).length - 1 ? "I checked · Finish" : "I checked · Continue")
                    : (panel.info.steps || []).length > 1 ? "Run this step" : "Run once"
                onPressed: ticket = panel.info.number
                onClicked: panel.approve(ticket)
            }
        }
    }
}
