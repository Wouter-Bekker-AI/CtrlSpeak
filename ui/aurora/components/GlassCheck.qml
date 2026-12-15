import QtQuick
import QtQuick.Controls
CheckBox {
    id: control
    spacing: 9
    implicitHeight: Math.max(34, contentItem.implicitHeight + 8)
    font.family: Theme.fontFamily
    font.pixelSize: 13
    focusPolicy: Qt.StrongFocus
    Accessible.name: text
    indicator: Rectangle {
        implicitWidth: 20
        implicitHeight: 20
        x: control.leftPadding
        y: control.height / 2 - height / 2
        radius: 5
        color: control.checked ? Theme.accent : "#FFFFFF"
        border.color: control.activeFocus ? Theme.text : control.checked ? Theme.accent : "#94A6D5"
        border.width: control.activeFocus ? 2 : 1
        Text { anchors.centerIn: parent; text: "✓"; color: "white"; font.pixelSize: 15; visible: control.checked }
    }
    contentItem: Text {
        text: control.text
        font: control.font
        color: control.enabled ? Theme.text : Theme.muted
        verticalAlignment: Text.AlignVCenter
        leftPadding: control.indicator.width + control.spacing
        wrapMode: Text.WordWrap
    }
}
