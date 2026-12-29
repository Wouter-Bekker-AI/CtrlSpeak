import QtQuick
import QtQuick.Controls

Switch {
    id: control
    spacing: 9
    padding: 0
    hoverEnabled: true
    focusPolicy: Qt.StrongFocus
    implicitHeight: Math.max(34, contentItem.implicitHeight + 8)
    implicitWidth: contentItem.implicitWidth
    font.family: Theme.fontFamily
    font.pixelSize: 12
    Accessible.name: text
    Accessible.role: Accessible.CheckBox
    Accessible.checked: checked

    indicator: Rectangle {
        id: track
        width: 38
        height: 22
        x: control.leftPadding
        y: Math.round((control.height - height) / 2)
        radius: 11
        color: control.enabled ? control.checked ? Theme.accent : (control.hovered ? "#8190B8" : "#8896B6") : "#B9C3DA"
        border.color: control.checked ? "#2053D0" : "#7786AA"
        Behavior on color { enabled: !Theme.reducedMotion; ColorAnimation { duration: 130 } }
        Rectangle {
            anchors.fill: parent
            anchors.margins: -3
            radius: 14
            border.width: 2
            border.color: "#103482"
            color: "transparent"
            visible: control.visualFocus
        }
        Rectangle {
            x: 3 + Math.round(control.visualPosition * (track.width - width - 6))
            y: 3
            width: 16
            height: 16
            radius: 8
            color: "white"
            scale: control.down ? 0.87 : 1
            Behavior on x { enabled: !control.down && !Theme.reducedMotion; NumberAnimation { duration: 150; easing.type: Easing.OutCubic } }
            Behavior on scale { enabled: !Theme.reducedMotion; NumberAnimation { duration: 85 } }
            Rectangle {
                anchors.centerIn: parent
                width: 6; height: 6; radius: 3
                color: control.checked ? Theme.accent : "transparent"
            }
        }
    }
    contentItem: Text {
        text: control.text
        textFormat: Text.PlainText
        font: control.font
        color: control.enabled ? Theme.text : Theme.muted
        verticalAlignment: Text.AlignVCenter
        leftPadding: control.indicator.width + control.spacing
        elide: Text.ElideRight
    }
}
