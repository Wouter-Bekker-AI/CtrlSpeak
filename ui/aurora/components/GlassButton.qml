import QtQuick
import QtQuick.Controls
Button {
    id: control
    property bool primary: false
    property bool danger: false
    implicitHeight: 40
    implicitWidth: Math.max(92, contentItem.implicitWidth + 30)
    leftPadding: 15
    rightPadding: 15
    topPadding: 10
    bottomPadding: 10
    hoverEnabled: true
    focusPolicy: Qt.StrongFocus
    font.family: Theme.fontFamily
    font.pixelSize: 13
    font.weight: primary ? Font.DemiBold : Font.Medium
    Accessible.name: text
    contentItem: Text {
        text: control.text
        font: control.font
        color: !control.enabled ? "#8793AF" : control.primary ? "white" : control.danger ? Theme.error : Theme.text
        horizontalAlignment: Text.AlignHCenter
        verticalAlignment: Text.AlignVCenter
        elide: Text.ElideRight
    }
    background: Rectangle {
        radius: 11
        border.width: control.activeFocus ? 2 : 1
        border.color: control.activeFocus ? "#07265F" : control.primary && control.enabled ? "#286EF9" : Theme.outline
        gradient: Gradient {
            GradientStop { position: 0; color: !control.enabled ? "#EDF0F9" : control.primary ? (control.down ? "#1B55D8" : control.hovered ? "#4E96FF" : "#397EFF") : (control.hovered ? "#FFFFFF" : "#F9FBFF") }
            GradientStop { position: 1; color: !control.enabled ? "#E5EAF5" : control.primary ? (control.down ? "#143CB8" : "#1245DE") : (control.down ? "#D4DFFD" : "#EAF0FF") }
        }
    }
}
