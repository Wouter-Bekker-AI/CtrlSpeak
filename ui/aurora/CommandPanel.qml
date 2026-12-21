import QtQuick
import QtQuick.Controls
import QtQuick.Layouts
import "components"

Rectangle {
    id: panel
    property var info: ({})
    signal approve(int number)
    signal dismiss()
    color: "#FAFCFF"
    border.width: 2; border.color: "#9AB8FA"; radius: 19
    ColumnLayout {
        anchors.fill: parent; anchors.margins: 17; spacing: 6
        RowLayout {
            Layout.fillWidth: true
            Image { source: "../../assets/aurora/commands.svg"; Layout.preferredHeight: 19; Layout.preferredWidth: 19 }
            Label { text: "CTRLSPEAK  /  COMMANDS"; color: Theme.accent; font.pixelSize: 11; font.bold: true; font.letterSpacing: 1 }
            Item { Layout.fillWidth: true }
            Label { text: panel.info.phase === "review" ? panel.info.seconds + " s" : "ESC"; color: Theme.muted; font.pixelSize: 11 }
        }
        Label { text: panel.info.title || ""; textFormat: Text.PlainText; color: Theme.text; font.pixelSize: 19; font.bold: true; Layout.fillWidth: true; elide: Text.ElideRight }
        Label { text: panel.info.message || ""; textFormat: Text.PlainText; color: Theme.muted; wrapMode: Text.Wrap; Layout.fillWidth: true; font.pixelSize: 13 }
        RowLayout {
            Layout.fillWidth: true
            visible: panel.info.phase === "review"
            GlassButton { Layout.fillWidth: true; text: "Cancel"; onClicked: panel.dismiss() }
            GlassButton {
                id: run; property int ticket: -1
                Layout.fillWidth: true; primary: true; text: "Run once"
                onPressed: ticket = panel.info.number
                onClicked: panel.approve(ticket)
            }
        }
    }
}
