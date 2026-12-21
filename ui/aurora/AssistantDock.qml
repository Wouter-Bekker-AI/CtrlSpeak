import QtQuick
import QtQuick.Controls
import QtQuick.Layouts
import "components"

Item {
    id: dock
    property var info: ({})
    property real level: 0
    signal stop()
    signal pause()
    readonly property bool hearing: info.phase === "listening"
    readonly property bool working: !!info.visible && info.phase !== "result"
    readonly property string shortcut: (info.key || "f8").toUpperCase()
    Rectangle {
        anchors.fill: parent; anchors.margins: 4; radius: height/2
        color: "#300D3157"
    }
    Rectangle {
        anchors.fill: parent; anchors.margins: 6; radius: height/2
        border.color: dock.hearing ? "#21D6C1" : "#FAFFFF"; border.width: 1.6
        gradient: Gradient {
            orientation: Gradient.Horizontal
            GradientStop { position: 0; color: "#E5F8FF" }
            GradientStop { position: .56; color: "#FBFCFF" }
            GradientStop { position: 1; color: "#E5E6FF" }
        }
        RowLayout {
            anchors.fill: parent; anchors.leftMargin: 9; anchors.rightMargin: 13; spacing: 10
            AssistantOrb { pulsing: true; listening: dock.hearing; level: dock.level }
            ColumnLayout {
                Layout.fillWidth: true; spacing: 2
                Label {
                    Layout.fillWidth: true; font.family: Theme.fontFamily; font.pixelSize: 14; font.bold: true
                    color: Theme.text; textFormat: Text.PlainText; elide: Text.ElideRight
                    text: dock.hearing ? (dock.info.handsFree ? "Listening · Hands-free" : "Listening")
                          : dock.working ? dock.info.title : "Desktop assistant"
                }
                Label {
                    Layout.fillWidth: true; font.family: Theme.fontFamily; font.pixelSize: 12
                    color: Theme.muted; textFormat: Text.PlainText; elide: Text.ElideRight
                    text: dock.info.numbers && dock.info.numbers.length
                          ? "Say a number · Esc to hide"
                          : dock.info.visible ? dock.info.message || "" : "Hold " + dock.shortcut + " to speak · Tap for hands-free"
                }
            }
            Rectangle {
                radius: 12; color: "#D3E5FF"; implicitWidth: 50; implicitHeight: 28
                visible: !dock.working && !dock.info.handsFree
                Label { anchors.centerIn: parent; text: dock.shortcut; font.bold: true; font.pixelSize: 13; color: "#1B57AC" }
            }
            Button {
                implicitWidth: 60; implicitHeight: 32; visible: dock.working || !!dock.info.handsFree
                text: dock.info.handsFree ? "Pause" : "Cancel"
                background: Rectangle { color: "#CEDFFE"; radius: 16 }
                onClicked: dock.pause()
            }
            Button {
                width: 30; implicitWidth: 30; implicitHeight: 30; text: "×"
                Accessible.name: "Stop assistant"
                contentItem: Text { text: "×"; horizontalAlignment: Text.AlignHCenter; verticalAlignment: Text.AlignVCenter; color: "#413C66"; font.pixelSize: 19 }
                background: Rectangle { color: "#FFFFFF"; radius: 15 }
                onClicked: dock.stop()
            }
        }
    }
}
